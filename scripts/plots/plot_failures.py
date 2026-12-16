"""Task 9: visualize representative failure cases (GT vs Ours 20-click prediction)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.click_sim import next_click
from ifseg.eval.metrics import compute_iou
from ifseg.eval.runner import _resize_mask, resolve_eval_split
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.interact.session import InteractiveSession
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _render_failure_pair(dataset: str, scene_name: str, obj_id: str, cfg) -> tuple[np.ndarray, np.ndarray, float]:
    scene = load_scene(dataset, scene_name)
    gs = GaussianModel.load(scene.gs_path, device="cuda")
    tdir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    base_name = "horns" if (dataset == "nvos" and scene_name.startswith("horns")) else scene_name
    feats = torch.load(cache_root / "lift" / dataset / base_name / f"ludvig_cont_ds{ds}.pt", map_location="cuda", weights_only=False)["feats"]

    obj = next(o for o in scene.objects if o.object_id == obj_id)
    cand, ev = resolve_eval_split(scene, obj)
    cam_map = scene.camera_map()
    sess = InteractiveSession(gs, scene, feats, cfg=cfg.interact, credit="ray", teacher_dir=tdir, downscale=ds)

    pred_c = {}
    for k in range(cfg.eval.max_clicks):
        vn, xy, pos = next_click(pred_c, {v: obj.masks[v] for v in cand}, cand, first=(k == 0))
        sess.add_click(cam_map[vn], xy, pos)
        for v in cand:
            c = cam_map[v]
            pred_c[v] = _resize_mask(sess.render_mask(c), (c.height, c.width), gs.device)

    ev_cam = cam_map[ev[0]]
    rgb = rasterize(gs, ev_cam, downscale=ds).image.clamp(0, 1).cpu().numpy()
    pred_m = sess.render_mask(ev_cam, downscale=ds)
    gt_m = _resize_mask(obj.masks[ev[0]], pred_m.shape, gs.device)
    iou = compute_iou(pred_m, gt_m) * 100.0

    gt_np = gt_m.cpu().numpy()
    pred_np = pred_m.cpu().numpy()
    gt_ov = rgb.copy()
    gt_ov[gt_np] = 0.55 * gt_ov[gt_np] + 0.45 * np.array([0.1, 0.85, 0.95], dtype=np.float32)
    pr_ov = rgb.copy()
    pr_ov[pred_np] = 0.55 * pr_ov[pred_np] + 0.45 * np.array([0.95, 0.25, 0.15], dtype=np.float32)
    return gt_ov, pr_ov, iou


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--out", default="experiments/20261216_paper/figs/failure_cases.png")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    cases = [
        ("lerf_mask", "ramen", "chopsticks"),
        ("lerf_mask", "teatime", "tea in a glass"),
        ("lerf_mask", "figurines", "porcelain hand"),
        ("spinnerf", "10", "1"),
    ]

    fig, axes = plt.subplots(len(cases), 2, figsize=(9, 3.0 * len(cases)), dpi=180)
    for row, (ds, sc, oid) in enumerate(cases):
        gt_ov, pr_ov, iou = _render_failure_pair(ds, sc, oid, cfg)
        axes[row, 0].imshow(gt_ov)
        axes[row, 0].set_title(f"{ds}/{sc}:{oid} (GT)", fontsize=9)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(pr_ov)
        axes[row, 1].set_title(f"Ours 20-click Pred (view IoU={iou:.1f}%)", fontsize=9)
        axes[row, 1].axis("off")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved failure case figure to {out_path}")


if __name__ == "__main__":
    main()
