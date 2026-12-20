"""Plan B B5: record an interactive DenseRaySession demo video (MP4) without GUI display."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.click_sim import next_click
from ifseg.eval.runner import _resize_mask, resolve_eval_split
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.interact.dense_ray import DenseRayCfg, DenseRaySession
from ifseg.lift.ludvig import lift_ludvig_features
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _put_label(frame_rgb: np.ndarray, text: str) -> np.ndarray:
    out = frame_rgb.copy()
    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 18 + 11 * len(text)), 42), (20, 20, 20), -1)
    cv2.putText(out, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="spinnerf/2")
    parser.add_argument("--out", default="experiments/20261220_b5_paper/viewer_demo.mp4")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    cfg = load_config("configs/default.yaml")
    ds_name, s_name = args.scene.split("/", 1)
    scene = load_scene(ds_name, s_name)
    gs = GaussianModel.load(scene.gs_path, device="cuda")
    tdir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    p = cache_root / "lift" / ds_name / s_name / f"ludvig_cont_ds{ds}.pt"
    feats = torch.load(p, map_location="cuda", weights_only=False)["feats"] if p.exists() else lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=ds, teacher_dir=tdir)

    dcfg = DenseRayCfg(kappa=10.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True)
    sess = DenseRaySession(gs, scene, feats, cfg=dcfg, downscale=ds, teacher_dir=tdir)

    obj = scene.objects[0]
    cand, ev = resolve_eval_split(scene, obj)
    cam_map = scene.camera_map()
    render_cams = [cam_map[v] for v in (ev + cand)[: min(18, len(ev) + len(cand))]]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []
    tint = np.array([0.1, 0.95, 0.25], dtype=np.float32)

    # Phase 1: Original scene flythrough (10 frames)
    for c in render_cams[:10]:
        rgb = (rasterize(gs, c, downscale=ds).image.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        frames.append(_put_label(rgb, f"{args.scene} | Original 3DGS"))

    # Phase 2: 3 interactive clicks with green selection highlight
    pred_c: dict = {}
    for k in range(3):
        vn, xy, pos = next_click(pred_c, {v: obj.masks[v] for v in cand}, cand, first=(k == 0))
        click_cam = cam_map[vn]
        sess.add_click(click_cam, xy, pos)
        for v in cand[:8]:
            c = cam_map[v]
            pred_c[v] = _resize_mask(sess.render_mask(c), (c.height, c.width), gs.device)

        rgb_f = rasterize(gs, click_cam, downscale=ds).image.clamp(0, 1).cpu().numpy()
        mask = sess.render_mask(click_cam, downscale=ds).cpu().numpy()
        ov = rgb_f.copy()
        ov[mask] = 0.55 * ov[mask] + 0.45 * tint
        ov_u8 = (ov * 255).astype(np.uint8)
        sx, sy = int(xy[0] / ds), int(xy[1] / ds)
        cv2.circle(ov_u8, (sx, sy), 7, (0, 255, 0) if pos else (255, 40, 40), -1)
        cv2.circle(ov_u8, (sx, sy), 9, (255, 255, 255), 2)
        tag = f"Click {k+1} ({'POS' if pos else 'NEG'}) | Selected: {int(sess.selection().sum().item()):,}"
        for _ in range(8):
            frames.append(_put_label(ov_u8, tag))

    # Phase 3: Highlighted multi-view orbit
    for c in render_cams[:12]:
        rgb_f = rasterize(gs, c, downscale=ds).image.clamp(0, 1).cpu().numpy()
        mask = sess.render_mask(c, downscale=ds).cpu().numpy()
        ov = rgb_f.copy()
        ov[mask] = 0.55 * ov[mask] + 0.45 * tint
        frames.append(_put_label((ov * 255).astype(np.uint8), "3D Selection Overlay (Multi-View)"))

    # Phase 4: Object removal preview (~selection())
    keep = ~sess.selection()
    gs_removed = gs.subset(keep)
    for c in render_cams[:12]:
        rgb_del = (rasterize(gs_removed, c, downscale=ds).image.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        frames.append(_put_label(rgb_del, "Object Removal Preview (~selection)"))

    H, W = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (W, H))
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"Saved demo video ({len(frames)} frames, {W}x{H} @ {args.fps}fps) to {out_path}")


if __name__ == "__main__":
    main()
