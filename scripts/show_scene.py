"""Demo script: render a view alongside its GT RGB and GT mask overlay."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ifseg.data import load_scene
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize 3DGS render + GT mask overlay.")
    parser.add_argument("--dataset", type=str, default="spinnerf")
    parser.add_argument("--scene", type=str, required=True)
    parser.add_argument("--view", type=str, default=None, help="Camera name or integer index among test views")
    parser.add_argument("--object_id", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    scene = load_scene(args.dataset, args.scene)
    gs = GaussianModel.load(scene.gs_path, device="cuda")

    cam_map = scene.camera_map()
    if args.view is None:
        cam = scene.cameras_by_split("test")[0]
    elif args.view in cam_map:
        cam = cam_map[args.view]
    else:
        idx = int(args.view)
        cam = scene.cameras_by_split("test")[idx]

    with torch.no_grad():
        out = rasterize(gs, cam)
    render_rgb = (out.image.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)

    with Image.open(cam.image_path) as im:
        gt_rgb = np.asarray(im.convert("RGB").resize((cam.width, cam.height)), dtype=np.uint8)

    overlay = render_rgb.copy()
    obj = None
    if args.object_id is not None:
        for o in scene.objects:
            if o.object_id == args.object_id:
                obj = o
                break
    elif scene.objects:
        for o in scene.objects:
            if cam.name in o.masks:
                obj = o
                break

    if obj is not None and cam.name in obj.masks:
        mask = obj.masks[cam.name].cpu().numpy()
        if mask.shape != (cam.height, cam.width):
            m_img = Image.fromarray(mask.astype(np.uint8) * 255).resize((cam.width, cam.height), Image.NEAREST)
            mask = np.asarray(m_img) > 0
        tint = np.array([255, 60, 60], dtype=np.float32)
        overlay_f = overlay.astype(np.float32)
        overlay_f[mask] = 0.55 * overlay_f[mask] + 0.45 * tint
        overlay = overlay_f.astype(np.uint8)

    panel = np.concatenate([gt_rgb, render_rgb, overlay], axis=1)
    if args.out is None:
        exp_dir = Path(os.environ.get("IFSEG_EXP", "experiments")) / "demos"
        exp_dir.mkdir(parents=True, exist_ok=True)
        out_path = exp_dir / f"show_{args.dataset}_{args.scene}_{Path(cam.name).stem}.png"
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(panel).save(out_path)
    print(f"Saved overlay panel to {out_path}")


if __name__ == "__main__":
    main()
