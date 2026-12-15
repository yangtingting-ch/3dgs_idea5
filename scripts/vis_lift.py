"""Demo script: compare rendered argmax_m q against teacher argmax_m pi on a test view."""

from __future__ import annotations

import argparse
import colorsys
import os
from pathlib import Path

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
        val = 0.85 + 0.15 * ((i % 2))
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        colors.append([int(r * 255), int(g * 255), int(b * 255)])
    return np.asarray(colors, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize lifted Gaussian prototypes vs teacher argmax.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--method", type=str, default="ludvig", choices=["ludvig"])
    parser.add_argument("--dataset", type=str, default="spinnerf")
    parser.add_argument("--scene", type=str, default="1")
    parser.add_argument("--view", type=str, default="0")
    parser.add_argument("--lift_path", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    scene = load_scene(args.dataset, args.scene)
    gs = GaussianModel.load(scene.gs_path, device="cuda")

    if args.lift_path is None:
        base = "horns" if (scene.dataset == "nvos" and scene.name.startswith("horns")) else scene.name
        lift_path = Path(os.environ["IFSEG_CACHE"]) / "lift" / scene.dataset / base / f"{args.method}.pt"
    else:
        lift_path = Path(args.lift_path)

    payload = torch.load(lift_path, map_location="cpu", weights_only=False)
    q = payload["q"].to(device="cuda", dtype=torch.float32)  # [N, M]
    protos = payload["protos"].to(device="cuda", dtype=torch.float32)
    M = int(q.shape[1])

    cam_map = scene.camera_map()
    test_cams = scene.cameras_by_split("test")
    cam = cam_map[args.view] if args.view in cam_map else test_cams[int(args.view)]

    downscale = 4 if cam.width > 2000 else 1
    with torch.no_grad():
        render_q = rasterize(gs, cam, colors=q, downscale=downscale)
        H, W = render_q.image.shape[:2]
        feat = load_features(scene, cam, (H, W)).to("cuda")
        pi = soft_assign(feat, protos, beta=float(payload.get("beta", cfg.proto.beta)))

    # Normalize rendered q by alpha so background does not skew argmax
    alpha = render_q.alpha[..., 0].clamp_min(1e-6)
    pred_dist = render_q.image / alpha[..., None]
    pred_ids = pred_dist.argmax(dim=-1).cpu().numpy()
    teacher_ids = pi.argmax(dim=-1).cpu().numpy()

    palette = _make_palette(M)
    pred_vis = palette[pred_ids]
    pred_vis[render_q.alpha[..., 0].cpu().numpy() < 0.05] = 0
    teacher_vis = palette[teacher_ids]

    panel = np.concatenate([pred_vis, teacher_vis], axis=1)
    if args.out is None:
        out_dir = Path(os.environ.get("IFSEG_EXP", "experiments")) / "demos"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"vis_lift_{args.method}_{args.dataset}_{args.scene}_{Path(cam.name).stem}.png"
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(panel).save(out_path)
    print(f"Saved lifted prototype comparison (left=rendered argmax q, right=teacher argmax pi) -> {out_path}")


if __name__ == "__main__":
    main()
