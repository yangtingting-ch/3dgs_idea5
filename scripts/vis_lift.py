"""Demo script: visualize lifted prototype argmax, entropy heatmaps, and 4x boundary zoom."""

from __future__ import annotations

import argparse
import colorsys
import math
import os
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.teacher.prototypes import soft_assign
from ifseg.teacher.sam2_features import load_features


def _make_palette(num_classes: int) -> np.ndarray:
    colors = []
    for i in range(num_classes):
        hue = (i * 0.618033988749895) % 1.0
        sat = 0.75 + 0.2 * ((i % 3) / 2.0)
        val = 0.85 + 0.15 * (i % 2)
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        colors.append([int(r * 255), int(g * 255), int(b * 255)])
    return np.asarray(colors, dtype=np.uint8)


def _render_argmax(gs: GaussianModel, cam, q: torch.Tensor, palette: np.ndarray, downscale: int) -> np.ndarray:
    with torch.no_grad():
        out = rasterize(gs, cam, colors=q, downscale=downscale)
    alpha = out.alpha[..., 0].clamp_min(1e-6)
    ids = (out.image / alpha[..., None]).argmax(dim=-1).cpu().numpy()
    vis = palette[ids]
    vis[out.alpha[..., 0].cpu().numpy() < 0.05] = 0
    return vis


def _render_entropy(gs: GaussianModel, cam, q: torch.Tensor, downscale: int) -> np.ndarray:
    M = int(q.shape[1])
    ent = -(q * torch.log(q.clamp_min(1e-12))).sum(dim=-1, keepdim=True) / math.log(M)
    with torch.no_grad():
        out = rasterize(gs, cam, colors=ent, downscale=downscale)
    alpha = out.alpha[..., 0].clamp_min(1e-6)
    norm_ent = (out.image[..., 0] / alpha).clamp(0.0, 1.0).cpu().numpy()
    cmap = matplotlib.colormaps["inferno"]
    rgb = (cmap(norm_ent)[..., :3] * 255.0).astype(np.uint8)
    rgb[out.alpha[..., 0].cpu().numpy() < 0.05] = 0
    return rgb


def _find_boundary_box(scene, cam, H: int, W: int, box_h: int, box_w: int) -> tuple[int, int, int, int]:
    """Find a crop box centered on an object mask boundary if available, else image center."""
    for obj in scene.objects:
        if cam.name in obj.masks:
            m = obj.masks[cam.name].cpu().numpy()
            if m.shape != (H, W):
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
            ys, xs = np.where(m)
            if len(ys) > 0:
                # Pick the rightmost/topmost edge pixel of the mask for boundary zoom
                cy = int(np.percentile(ys, 25))
                cx = int(np.percentile(xs, 85))
                y0 = max(0, min(H - box_h, cy - box_h // 2))
                x0 = max(0, min(W - box_w, cx - box_w // 2))
                return y0, y0 + box_h, x0, x0 + box_w
    y0 = max(0, (H - box_h) // 2)
    x0 = max(0, (W - box_w) // 2)
    return y0, y0 + box_h, x0, x0 + box_w


def _zoom_4x(img: np.ndarray, box: tuple[int, int, int, int], target_hw: tuple[int, int]) -> np.ndarray:
    y0, y1, x0, x1 = box
    crop = Image.fromarray(img[y0:y1, x0:x1])
    return np.asarray(crop.resize((target_hw[1], target_hw[0]), resample=Image.NEAREST))


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize lifted Gaussian prototypes vs teacher / LUDVIG.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--method", type=str, default="ludvig", choices=["ludvig", "em"])
    parser.add_argument("--dataset", type=str, default="spinnerf")
    parser.add_argument("--scene", type=str, default="1")
    parser.add_argument("--view", type=str, default="0")
    parser.add_argument("--lift_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    scene = load_scene(args.dataset, args.scene)
    gs = GaussianModel.load(scene.gs_path, device="cuda")

    base = "horns" if (scene.dataset == "nvos" and scene.name.startswith("horns")) else scene.name
    lift_dir = Path(os.environ["IFSEG_CACHE"]) / "lift" / scene.dataset / base
    lift_path = Path(args.lift_path) if args.lift_path is not None else lift_dir / f"{args.method}.pt"

    payload = torch.load(lift_path, map_location="cpu", weights_only=False)
    q = payload["q"].to(device="cuda", dtype=torch.float32)
    protos = payload["protos"].to(device="cuda", dtype=torch.float32)
    M = int(q.shape[1])
    palette = _make_palette(M)

    cam_map = scene.camera_map()
    test_cams = scene.cameras_by_split("test")
    cam = cam_map[args.view] if args.view in cam_map else test_cams[int(args.view)]

    downscale = 4 if cam.width > 2000 else 1
    out_dir = Path(args.out_dir) if args.out_dir is not None else Path(os.environ.get("IFSEG_EXP", "experiments")) / "demos"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(cam.name).stem

    pred_vis = _render_argmax(gs, cam, q, palette, downscale=downscale)
    H, W = pred_vis.shape[:2]
    with torch.no_grad():
        feat = load_features(scene, cam, (H, W)).to("cuda")
        pi = soft_assign(feat, protos, beta=float(payload.get("beta", cfg.proto.beta)))
    teacher_vis = palette[pi.argmax(dim=-1).cpu().numpy()]

    if args.method == "ludvig":
        panel = np.concatenate([pred_vis, teacher_vis], axis=1)
        out_path = out_dir / f"vis_lift_ludvig_{args.dataset}_{args.scene}_{stem}.png"
        Image.fromarray(panel).save(out_path)
        print(f"Saved LUDVIG vs teacher comparison -> {out_path}")
        return

    # EM mode: compare LUDVIG vs EM argmax, entropy heatmaps, and 4x boundary zoom
    ludvig_path = lift_dir / "ludvig.pt"
    if not ludvig_path.exists():
        raise FileNotFoundError(f"Expected LUDVIG lift at {ludvig_path} for comparison.")
    q_lud = torch.load(ludvig_path, map_location="cpu", weights_only=False)["q"].to(device="cuda", dtype=torch.float32)
    lud_vis = _render_argmax(gs, cam, q_lud, palette, downscale=downscale)

    panel_cmp = np.concatenate([lud_vis, pred_vis, teacher_vis], axis=1)
    p_cmp = out_dir / f"vis_lift_em_{args.dataset}_{args.scene}_{stem}.png"
    Image.fromarray(panel_cmp).save(p_cmp)

    ent_lud = _render_entropy(gs, cam, q_lud, downscale=downscale)
    ent_em = _render_entropy(gs, cam, q, downscale=downscale)
    p_ent = out_dir / f"vis_entropy_em_{args.dataset}_{args.scene}_{stem}.png"
    Image.fromarray(np.concatenate([ent_lud, ent_em], axis=1)).save(p_ent)

    with torch.no_grad():
        rgb_out = rasterize(gs, cam, downscale=downscale)
    rgb_vis = (rgb_out.image.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    box = _find_boundary_box(scene, cam, H, W, max(32, H // 4), max(32, W // 4))
    z_rgb = _zoom_4x(rgb_vis, box, (H, W))
    z_lud = _zoom_4x(lud_vis, box, (H, W))
    z_em = _zoom_4x(pred_vis, box, (H, W))
    z_ent = _zoom_4x(ent_em, box, (H, W))
    p_zoom = out_dir / f"vis_zoom4x_em_{args.dataset}_{args.scene}_{stem}.png"
    Image.fromarray(np.concatenate([z_rgb, z_lud, z_em, z_ent], axis=1)).save(p_zoom)

    print(f"Saved EM argmax comparison (LUDVIG | EM | Teacher) -> {p_cmp}")
    print(f"Saved entropy comparison (LUDVIG | EM) -> {p_ent}")
    print(f"Saved 4x boundary zoom (RGB | LUDVIG | EM | EM Entropy) -> {p_zoom}")


if __name__ == "__main__":
    main()
