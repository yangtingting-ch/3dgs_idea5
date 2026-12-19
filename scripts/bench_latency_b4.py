"""Plan B Gate B4 exclusive-GPU 100-click latency breakdown benchmark."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.gs.model import GaussianModel
from ifseg.interact.dense_ray import DenseRayCfg, DenseRaySession
from ifseg.lift.ludvig import lift_ludvig_features
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _pct(vals: list[float]) -> dict[str, float]:
    return {
        "p50": round(float(np.percentile(vals, 50)), 2),
        "p95": round(float(np.percentile(vals, 95)), 2),
        "mean": round(float(np.mean(vals)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="spinnerf/2")
    parser.add_argument("--n-clicks", type=int, default=100)
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--out", default="experiments/20261220_b4_test/latency.json")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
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
    train_cams = scene.cameras_by_split("train")
    cam0 = train_cams[0]
    cx, cy = cam0.width // 2, cam0.height // 2

    # Warmup
    for _ in range(5):
        sess.reset()
        sess.add_click(cam0, (cx, cy), positive=True)
        _ = sess.render_mask(cam0)
    torch.cuda.synchronize()

    t_sam_cold, t_sam_cached, t_ray, t_map, t_render = [], [], [], [], []

    for i in range(args.n_clicks):
        cam = train_cams[i % min(10, len(train_cams))]
        px = int(cam.width * (0.35 + 0.03 * (i % 10)))
        py = int(cam.height * (0.35 + 0.03 * ((i // 10) % 10)))

        # 1. Cold new-view SAM2 mask prediction
        sess.reset()
        sess._sam_embed_cam = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prob, valid, conf = sess._predict_soft_mask(cam, [(px, py)], [1])
        torch.cuda.synchronize()
        t_sam_cold.append((time.perf_counter() - t0) * 1000.0)

        # 2. Cached same-view SAM2 mask prediction
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prob, valid, conf = sess._predict_soft_mask(cam, [(px, py), (px + 5, py + 5)], [1, 0])
        torch.cuda.synchronize()
        t_sam_cached.append((time.perf_counter() - t0) * 1000.0)

        # 3. Ray weights (topk_weights + feature-consistency attribution)
        sess._view_topk_cache.pop(cam.name, None)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        e_pos, e_neg = sess._compute_view_ray_evidence(cam, [(px, py)], [1])
        torch.cuda.synchronize()
        # Subtract cached SAM2 time from _compute_view_ray_evidence to isolate ray+topk
        t_ray.append(max(0.0, (time.perf_counter() - t0) * 1000.0 - t_sam_cached[-1]))

        # 4. 3D MAP solve
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_prior = sess._solve_3d_map(e_pos, e_neg)
        _ = (dcfg.prior_strength * s_prior + e_pos) / (dcfg.prior_strength + e_pos + e_neg).clamp_min(1e-8)
        torch.cuda.synchronize()
        t_map.append((time.perf_counter() - t0) * 1000.0)

        # 5. Render mask
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = sess.render_mask(cam)
        torch.cuda.synchronize()
        t_render.append((time.perf_counter() - t0) * 1000.0)

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "scene": args.scene,
        "num_gaussians": int(gs.num_gaussians),
        "resolution": f"{cam0.width}x{cam0.height} (ds={ds})",
        "n_clicks": args.n_clicks,
        "sam2_new_view_ms": _pct(t_sam_cold),
        "sam2_cached_view_ms": _pct(t_sam_cached),
        "ray_attribution_ms": _pct(t_ray),
        "map_solve_ms": _pct(t_map),
        "render_mask_ms": _pct(t_render),
        "total_cached_view_ms": _pct([a + b + c + d for a, b, c, d in zip(t_sam_cached, t_ray, t_map, t_render)]),
        "total_new_view_ms": _pct([a + b + c + d for a, b, c, d in zip(t_sam_cold, t_ray, t_map, t_render)]),
    }
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
