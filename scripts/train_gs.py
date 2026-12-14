"""Train 3D Gaussian Splatting models using gsplat for scenes in ifseg."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from PIL import Image
from plyfile import PlyData
from tqdm import tqdm

from ifseg.config import load_data_config
from ifseg.data import list_scenes, load_scene
from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel


def _load_rgb(path: str, target_wh: tuple[int, int] | None = None) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if target_wh is not None and im.size != target_wh:
            im = im.resize(target_wh, resample=Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)  # [H, W, 3]


def _ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute SSIM between two ``[1, 3, H, W]`` tensors in ``[0, 1]``."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    coords = torch.arange(window_size, dtype=img1.dtype, device=img1.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :])[None, None].expand(3, 1, window_size, window_size).contiguous()
    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=3)
    mu2 = F.conv2d(img2, window, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=3) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return (num / den).mean()


def _rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    c0 = 0.28209479177387814
    return (rgb - 0.5) / c0


def _knn_dist2(points: torch.Tensor, k: int = 4) -> torch.Tensor:
    """Estimate initial isotropic squared scale from nearest neighbor distances."""
    n = points.shape[0]
    if n <= k:
        return torch.full((n,), 0.01, device=points.device, dtype=torch.float32)
    # Chunked pairwise distance on GPU to avoid O(N^2) memory
    sample_idx = torch.randperm(n, device=points.device)[: min(n, 10000)]
    ref = points[sample_idx]
    dists = []
    for start in range(0, n, 4096):
        chunk = points[start : start + 4096]
        d2 = torch.cdist(chunk, ref).pow(2)
        vals, _ = torch.topk(d2, k=min(k, ref.shape[0]), largest=False, dim=-1)
        dists.append(vals[:, 1:].mean(dim=-1).clamp_min(1e-7))
    return torch.cat(dists, dim=0)


def _read_colmap_points3d(sparse_dir: Path) -> tuple[torch.Tensor, torch.Tensor] | None:
    bin_p = sparse_dir / "points3D.bin"
    ply_p = sparse_dir / "points3D.ply"
    if bin_p.exists():
        xyzs = []
        rgbs = []
        with open(bin_p, "rb") as f:
            num_pts = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num_pts):
                _pid = struct.unpack("<Q", f.read(8))[0]
                x, y, z = struct.unpack("<ddd", f.read(24))
                r, g, b = struct.unpack("<BBB", f.read(3))
                _err = struct.unpack("<d", f.read(8))[0]
                track_len = struct.unpack("<Q", f.read(8))[0]
                f.seek(8 * track_len, os.SEEK_CUR)
                xyzs.append((x, y, z))
                rgbs.append((r / 255.0, g / 255.0, b / 255.0))
        if xyzs:
            return torch.tensor(xyzs, dtype=torch.float32), torch.tensor(rgbs, dtype=torch.float32)
    if ply_p.exists():
        ply = PlyData.read(str(ply_p))["vertex"]
        xyz = np.stack([ply["x"], ply["y"], ply["z"]], axis=-1).astype(np.float32)
        if "red" in ply.data.dtype.names:
            rgb = np.stack([ply["red"], ply["green"], ply["blue"]], axis=-1).astype(np.float32) / 255.0
        else:
            rgb = np.full_like(xyz, 0.5)
        return torch.from_numpy(xyz), torch.from_numpy(rgb)
    return None


def _init_points(scene: Scene, train_cams: list[Camera], num_random: int = 50000) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Load sparse 3D points if available or sample points inside camera frustums."""
    cam_centers = []
    for c in train_cams:
        R = c.viewmat[:3, :3]
        t = c.viewmat[:3, 3]
        cam_centers.append(-(R.T @ t))
    centers = torch.stack(cam_centers, dim=0)
    center_mean = centers.mean(dim=0)
    cam_radius = (centers - center_mean).norm(dim=-1).max().item()
    scene_scale = max(cam_radius * 1.1, 1.0)

    # Check COLMAP sparse dir if dataset provides one
    data_cfg = load_data_config()
    sparse_dir: Path | None = None
    if scene.dataset == "lerf_mask":
        sparse_dir = Path(data_cfg["lerf_mask"]["root"]) / scene.name / "sparse" / "0"
    elif scene.dataset == "nvos":
        base_name = "horns" if scene.name.startswith("horns") else scene.name
        sparse_dir = Path(data_cfg["nvos"]["llff_root"]) / base_name / "sparse" / "0"

    if sparse_dir is not None and sparse_dir.is_dir():
        pts = _read_colmap_points3d(sparse_dir)
        if pts is not None:
            xyz, rgb = pts
            return xyz, rgb, scene_scale

    # Frustum sampling for datasets without COLMAP points3D (e.g. SPIn-NeRF):
    # Estimate the scene focus point by intersecting training camera optical axes.
    rays_o, rays_d = [], []
    for c in train_cams:
        R = c.viewmat[:3, :3]
        t = c.viewmat[:3, 3]
        o = -(R.T @ t)
        d = R.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
        d = d / d.norm().clamp_min(1e-8)
        rays_o.append(o)
        rays_d.append(d)
    eye3 = torch.eye(3, dtype=torch.float32)
    A = sum(eye3 - torch.outer(d, d) for d in rays_d) + 1e-4 * eye3
    b = sum((eye3 - torch.outer(d, d)) @ o for o, d in zip(rays_o, rays_d))
    p_focus = torch.linalg.solve(A, b)
    focus_dists = torch.stack([(p_focus - o).dot(d) for o, d in zip(rays_o, rays_d)])
    med_dist = float(focus_dists.median().item())
    if not math.isfinite(med_dist) or med_dist <= 0.1:
        med_dist = max(scene_scale * 2.0, 10.0)
    scene_scale = max(scene_scale, med_dist * 1.0)

    per_cam = max(1, num_random // len(train_cams))
    xyz_list, rgb_list = [], []
    z_min = max(1.0, 0.35 * med_dist)
    z_max = max(z_min * 4.0, 8.0 * med_dist)
    for cam in train_cams:
        img = _load_rgb(cam.image_path, (cam.width, cam.height))
        u = torch.randint(0, cam.width, (per_cam,))
        v = torch.randint(0, cam.height, (per_cam,))
        rgb = img[v, u]  # [P, 3]
        fx, fy = cam.K[0, 0], cam.K[1, 1]
        cx, cy = cam.K[0, 2], cam.K[1, 2]
        dirs_cam = torch.stack([(u.float() - cx) / fx, (v.float() - cy) / fy, torch.ones(per_cam)], dim=-1)
        depth = torch.exp(torch.empty(per_cam).uniform_(math.log(z_min), math.log(z_max)))
        pts_cam = dirs_cam * depth[:, None]
        R = cam.viewmat[:3, :3]
        t = cam.viewmat[:3, 3]
        pts_world = (pts_cam - t[None]) @ R
        xyz_list.append(pts_world)
        rgb_list.append(rgb)
    return torch.cat(xyz_list, dim=0), torch.cat(rgb_list, dim=0), scene_scale


def _build_splats(xyz: torch.Tensor, rgb: torch.Tensor, sh_degree: int = 3, device: str = "cuda") -> tuple[torch.nn.ParameterDict, dict[str, torch.optim.Optimizer]]:
    xyz = xyz.to(device)
    rgb = rgb.to(device)
    n = xyz.shape[0]
    dist2 = _knn_dist2(xyz)
    scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
    quats = torch.zeros((n, 4), device=device, dtype=torch.float32)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((n,), 0.1, device=device, dtype=torch.float32))
    sh0 = _rgb_to_sh0(rgb)[:, None, :]
    k_rest = (sh_degree + 1) ** 2 - 1
    shN = torch.zeros((n, k_rest, 3), device=device, dtype=torch.float32)

    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(xyz),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(quats),
            "opacities": torch.nn.Parameter(opacities),
            "sh0": torch.nn.Parameter(sh0),
            "shN": torch.nn.Parameter(shN),
        }
    ).to(device)
    return splats


def _downscale_cam(cam: Camera, downscale: int) -> Camera:
    if downscale <= 1:
        return cam
    W = max(1, cam.width // downscale)
    H = max(1, cam.height // downscale)
    K = cam.K.clone()
    K[0, 0] *= W / float(cam.width)
    K[0, 2] *= W / float(cam.width)
    K[1, 1] *= H / float(cam.height)
    K[1, 2] *= H / float(cam.height)
    return Camera(
        name=cam.name,
        K=K,
        viewmat=cam.viewmat.clone(),
        width=W,
        height=H,
        image_path=cam.image_path,
        split=cam.split,
    )


def train_scene(
    dataset: str,
    scene_name: str,
    max_steps: int = 30000,
    downscale: int = 1,
    seed: int = 0,
    sh_degree: int = 3,
    strategy_name: str = "mcmc",
    cap_max: int = 600000,
    force: bool = False,
) -> dict:
    """Train a 3DGS model for ``(dataset, scene_name)`` and save under ``$IFSEG_CACHE/gs``."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    cache_root = Path(os.environ["IFSEG_CACHE"])
    base_scene = "horns" if (dataset == "nvos" and scene_name.startswith("horns")) else scene_name
    out_dir = cache_root / "gs" / dataset / base_scene
    ckpt_path = out_dir / "ckpts" / f"ckpt_{max_steps - 1}.pt"
    ply_path = out_dir / "point_cloud.ply"
    metrics_path = out_dir / "metrics.json"

    if metrics_path.exists() and ply_path.exists() and not force:
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpts").mkdir(parents=True, exist_ok=True)

    scene = load_scene(dataset, scene_name)
    # Auto-downscale huge 4K LLFF images (width > 2000) unless overridden
    eff_downscale = downscale
    if eff_downscale <= 1 and scene.cameras[0].width > 2000:
        eff_downscale = 4

    train_cams = [_downscale_cam(c, eff_downscale) for c in scene.cameras_by_split("train")]
    test_cams = [_downscale_cam(c, eff_downscale) for c in scene.cameras_by_split("test")]

    device = "cuda"
    train_imgs_cpu = [(_load_rgb(c.image_path, (c.width, c.height)) * 255.0).byte() for c in train_cams]
    train_Ks = [c.K.to(device)[None] for c in train_cams]
    train_viewmats = [c.viewmat.to(device)[None] for c in train_cams]

    xyz, rgb, scene_scale = _init_points(scene, train_cams)
    splats = _build_splats(xyz, rgb, sh_degree=sh_degree, device=device)

    lr_scales = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    optimizers = {
        k: torch.optim.Adam([{"params": splats[k], "lr": lr_scales[k], "name": k}], eps=1e-15)
        for k in splats.keys()
    }
    means_sched = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
    )

    if strategy_name == "mcmc":
        strategy = MCMCStrategy(cap_max=cap_max, verbose=False)
        strategy.check_sanity(splats, optimizers)
        strategy_state = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(verbose=False, absgrad=False)
        strategy.check_sanity(splats, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    t0 = time.time()
    order = np.arange(len(train_cams))
    idx_ptr = len(order)

    pbar = tqdm(range(max_steps), desc=f"{dataset}/{base_scene}", mininterval=10.0)
    for step in pbar:
        if idx_ptr >= len(order):
            np.random.shuffle(order)
            idx_ptr = 0
        ci = int(order[idx_ptr])
        idx_ptr += 1

        cam = train_cams[ci]
        gt = train_imgs_cpu[ci].to(device=device, dtype=torch.float32) / 255.0
        active_sh = min(step // 1000, sh_degree)
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        scales_act = torch.exp(splats["scales"])
        opac_act = torch.sigmoid(splats["opacities"])

        renders, alphas, info = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=scales_act,
            opacities=opac_act,
            colors=colors,
            viewmats=train_viewmats[ci],
            Ks=train_Ks[ci],
            width=cam.width,
            height=cam.height,
            sh_degree=active_sh,
            backgrounds=None,
            render_mode="RGB",
            rasterize_mode="classic",
            packed=True,
        )
        pred = renders[0]
        l1 = F.l1_loss(pred, gt)
        ssim_val = _ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val)
        if strategy_name == "mcmc":
            loss = loss + 0.01 * opac_act.abs().mean() + 0.01 * scales_act.abs().mean()

        strategy.step_pre_backward(splats, optimizers, strategy_state, step, info)
        loss.backward()

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_sched.step()
        if strategy_name == "mcmc":
            strategy.step_post_backward(
                splats,
                optimizers,
                strategy_state,
                step,
                info,
                lr=optimizers["means"].param_groups[0]["lr"],
            )
        else:
            strategy.step_post_backward(splats, optimizers, strategy_state, step, info, packed=True)
        if step % 3000 == 0:
            pbar.set_postfix(N=int(splats["means"].shape[0]))

    elapsed = time.time() - t0

    # Save checkpoint and PLY
    torch.save({"step": max_steps - 1, "splats": {k: v.detach().cpu() for k, v in splats.items()}}, ckpt_path)
    gs_model = GaussianModel.from_ckpt(ckpt_path, device=device)
    gs_model.save_ply(ply_path)

    # Evaluate test PSNR and sampled train PSNR
    psnrs = []
    train_psnrs = []
    with torch.no_grad():
        for cam in test_cams:
            gt = _load_rgb(cam.image_path, (cam.width, cam.height)).to(device)
            renders, _, _ = rasterization(
                means=gs_model.means,
                quats=gs_model.quats,
                scales=gs_model.scales,
                opacities=gs_model.opacities,
                colors=gs_model.sh,
                viewmats=cam.viewmat.to(device)[None],
                Ks=cam.K.to(device)[None],
                width=cam.width,
                height=cam.height,
                sh_degree=sh_degree,
                backgrounds=None,
                render_mode="RGB",
                rasterize_mode="classic",
                packed=True,
            )
            pred = renders[0].clamp(0.0, 1.0)
            mse = F.mse_loss(pred, gt).item()
            psnr = -10.0 * math.log10(max(mse, 1e-10))
            psnrs.append(psnr)
        for cam in train_cams[:10]:
            gt = _load_rgb(cam.image_path, (cam.width, cam.height)).to(device)
            renders, _, _ = rasterization(
                means=gs_model.means,
                quats=gs_model.quats,
                scales=gs_model.scales,
                opacities=gs_model.opacities,
                colors=gs_model.sh,
                viewmats=cam.viewmat.to(device)[None],
                Ks=cam.K.to(device)[None],
                width=cam.width,
                height=cam.height,
                sh_degree=sh_degree,
                backgrounds=None,
                render_mode="RGB",
                rasterize_mode="classic",
                packed=True,
            )
            pred = renders[0].clamp(0.0, 1.0)
            mse = F.mse_loss(pred, gt).item()
            train_psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))

    metrics = {
        "dataset": dataset,
        "scene": base_scene,
        "max_steps": max_steps,
        "downscale": eff_downscale,
        "num_gaussians": gs_model.num_gaussians,
        "train_psnr": float(np.mean(train_psnrs)) if train_psnrs else 0.0,
        "test_psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "test_psnrs": {c.name: float(p) for c, p in zip(test_cams, psnrs)},
        "train_seconds": float(elapsed),
        "gpu": torch.cuda.get_device_name(0),
        "ckpt_path": str(ckpt_path),
        "ply_path": str(ply_path),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[DONE] {dataset}/{base_scene}: N={gs_model.num_gaussians}, train_psnr={metrics['train_psnr']:.2f} dB, test_psnr={metrics['test_psnr']:.2f} dB, time={elapsed:.1f}s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3DGS models with gsplat.")
    parser.add_argument("--dataset", type=str, default="spinnerf", choices=["spinnerf", "nvos", "lerf_mask", "all"])
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--all", action="store_true", help="Train all scenes in the selected dataset")
    parser.add_argument("--max_steps", type=int, default=30000)
    parser.add_argument("--downscale", type=int, default=1)
    parser.add_argument("--strategy", type=str, default="mcmc", choices=["mcmc", "default"])
    parser.add_argument("--cap_max", type=int, default=600000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = ["spinnerf", "nvos", "lerf_mask"]
    else:
        datasets = [args.dataset]

    if args.all or args.dataset == "all":
        for ds in datasets:
            seen = set()
            for s in list_scenes(ds):
                base = "horns" if (ds == "nvos" and s.startswith("horns")) else s
                if base in seen:
                    continue
                seen.add(base)
                train_scene(
                    ds,
                    s,
                    max_steps=args.max_steps,
                    downscale=args.downscale,
                    seed=args.seed,
                    strategy_name=args.strategy,
                    cap_max=args.cap_max,
                    force=args.force,
                )
    else:
        if not args.scene:
            raise SystemExit("Specify --scene or --all")
        train_scene(
            args.dataset,
            args.scene,
            max_steps=args.max_steps,
            downscale=args.downscale,
            seed=args.seed,
            strategy_name=args.strategy,
            cap_max=args.cap_max,
            force=args.force,
        )


if __name__ == "__main__":
    main()
