"""Plan B Gate B3 dev-only evaluation: DenseRaySession and its core ablations on locked dev split."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.nvos_eval import eval_nvos_object
from ifseg.eval.runner import run_noc
from ifseg.eval.stats import load_splits
from ifseg.gs.model import GaussianModel
from ifseg.interact.dense_ray import DenseRayCfg, DenseRaySession
from ifseg.lift.ludvig import lift_ludvig_features
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _load_or_lift(gs: GaussianModel, scene, cfg, ds: int, tdir: str) -> tuple[torch.Tensor, float]:
    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    base_name = "horns" if (scene.dataset == "nvos" and scene.name.startswith("horns")) else scene.name
    p = cache_root / "lift" / scene.dataset / base_name / f"ludvig_cont_ds{ds}.pt"
    if p.exists():
        b = torch.load(p, map_location="cuda", weights_only=False)
        return b["feats"], float(b["seconds"])
    t0 = time.perf_counter()
    f = lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=ds, teacher_dir=tdir)
    secs = time.perf_counter() - t0
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"feats": f.cpu(), "seconds": secs}, p)
    return f, secs


def _summarize_mv(recs: list[dict]) -> dict:
    valid = [r for r in recs if not r.get("skipped", False)]
    if not valid:
        return {"n_eval": 0}
    lats = [x for r in valid for x in r["latencies_ms"]]
    return {
        "n_eval": len(valid),
        "NoC@85": float(np.mean([r["noc"]["0.85"] for r in valid])),
        "NoC@90": float(np.mean([r["noc"]["0.90"] for r in valid])),
        "mIoU@1": float(np.mean([r["ious"][0] * 100.0 for r in valid])),
        "mIoU@3": float(np.mean([r["ious"][min(2, len(r["ious"]) - 1)] * 100.0 for r in valid])),
        "mIoU@5": float(np.mean([r["ious"][min(4, len(r["ious"]) - 1)] * 100.0 for r in valid])),
        "BIoU": float(np.mean([r["final_biou"] * 100.0 for r in valid])),
        "P50_ms": float(np.percentile(lats, 50)) if lats else 0.0,
    }


def _summarize_nvos(recs: list[dict]) -> dict:
    if not recs:
        return {"n_eval": 0}
    lats = [x for r in recs for x in r["latencies_ms"]]
    return {
        "n_eval": len(recs),
        "mIoU": float(np.mean([r["iou"] * 100.0 for r in recs])),
        "PixelAcc": float(np.mean([r["pixel_acc"] * 100.0 for r in recs])),
        "BIoU": float(np.mean([r["biou"] * 100.0 for r in recs])),
        "P50_ms": float(np.percentile(lats, 50)) if lats else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--out", default="experiments/20261217_b3_dev")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    splits = load_splits(args.splits)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants: dict[str, DenseRayCfg] = {
        "dense_ray_full": DenseRayCfg(kappa=5.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True),
        "dense_ray_k0": DenseRayCfg(kappa=0.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True),
        "dense_ray_noprior": DenseRayCfg(kappa=5.0, prior_strength=0.0, use_semantic_prior=False),
        "dense_ray_p05": DenseRayCfg(kappa=5.0, prior_strength=0.5, use_semantic_prior=True, use_spatial_feats=True),
        "dense_ray_k10": DenseRayCfg(kappa=10.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True),
    }

    results: dict = {
        "split": "dev",
        "variants": {k: asdict(v) for k, v in variants.items()},
        "multiview": {},
        "nvos": {},
    }

    # 1. SPIn-NeRF & LERF-Mask dev
    for ds_name in ("spinnerf", "lerf_mask"):
        recs = {k: [] for k in variants}
        for s_name in splits[ds_name]["dev"]:
            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
            feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)

            # Share topk cache across variants on the same scene for fast dev iteration
            shared_topk: dict = {}
            for v_name, dcfg in variants.items():
                for obj in scene.objects:
                    def _factory(dc=dcfg, fl=feats, sc=secs, td=tdir, d=ds):
                        s = DenseRaySession(gs, scene, fl, cfg=dc, downscale=d, teacher_dir=td, setup_sec=sc)
                        s._view_topk_cache = shared_topk
                        return s

                    r = run_noc(
                        _factory, scene, obj,
                        max_clicks=cfg.eval.max_clicks,
                        iou_thresholds=cfg.eval.iou_thresholds,
                        boundary_dilation=cfg.eval.boundary_dilation,
                        k_list=cfg.eval.k_list,
                        click_seed=0,
                    )
                    r["scene"] = s_name
                    r["object"] = obj.object_id
                    recs[v_name].append(r)
                    if not r.get("skipped", False):
                        print(f"[{ds_name}/{s_name}:{obj.object_id}] {v_name:18s} NoC85={r['noc']['0.85']:2d} mIoU@1={r['ious'][0]*100:5.1f}% IoU={r['final_iou']*100:5.1f}% BIoU={r['final_biou']*100:5.1f}%")

        results["multiview"][ds_name] = {
            "summary": {k: _summarize_mv(recs[k]) for k in variants},
            "records": recs,
        }

    # 2. NVOS dev
    nvos_recs = {k: [] for k in variants}
    for s_name in splits["nvos"]["dev"]:
        scene = load_scene("nvos", s_name)
        gs = GaussianModel.load(scene.gs_path, device="cuda")
        tdir = str(default_teacher_dir(scene.dataset, scene.name))
        extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
        ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
        feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)
        shared_topk = {}

        for v_name, dcfg in variants.items():
            def _factory(dc=dcfg, fl=feats, sc=secs, td=tdir, d=ds):
                s = DenseRaySession(gs, scene, fl, cfg=dc, downscale=d, teacher_dir=td, setup_sec=sc)
                s._view_topk_cache = shared_topk
                return s

            r = eval_nvos_object(_factory, scene, n_pos=10, n_neg=10, seed=0, boundary_dilation=cfg.eval.boundary_dilation)
            nvos_recs[v_name].append(r)
            print(f"[NVOS/{s_name}] {v_name:18s} IoU={r['iou']*100:5.2f}% Acc={r['pixel_acc']*100:5.2f}% BIoU={r['biou']*100:5.2f}%")

    results["nvos"] = {
        "summary": {k: _summarize_nvos(nvos_recs[k]) for k in variants},
        "records": nvos_recs,
    }

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Plan B Gate B3 `dev` 集对比报告（DenseRaySession）",
        "",
        "## 1. 多视图 NoC（SPIn-NeRF dev & LERF-Mask dev）",
        "",
        "| Dataset | Variant | n | NoC@85 ↓ | NoC@90 ↓ | mIoU@1 ↑ | mIoU@3 ↑ | mIoU@5 ↑ | BIoU ↑ | P50 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_name in ("spinnerf", "lerf_mask"):
        for v_name in variants:
            s = results["multiview"][ds_name]["summary"][v_name]
            lines.append(
                f"| {ds_name} | {v_name} | {s['n_eval']} | {s['NoC@85']:.2f} | {s['NoC@90']:.2f} | "
                f"{s['mIoU@1']:.2f} | {s['mIoU@3']:.2f} | {s['mIoU@5']:.2f} | {s['BIoU']:.2f} | {s['P50_ms']:.1f} |"
            )

    lines += [
        "",
        "## 2. NVOS dev（fern, flower）",
        "",
        "| Variant | n | mIoU ↑ | PixelAcc ↑ | BIoU ↑ | P50 (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for v_name in variants:
        s = results["nvos"]["summary"][v_name]
        lines.append(
            f"| {v_name} | {s['n_eval']} | {s['mIoU']:.2f} | {s['PixelAcc']:.2f} | {s['BIoU']:.2f} | {s['P50_ms']:.1f} |"
        )

    rep = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(rep, encoding="utf-8")
    print("\n" + rep)


if __name__ == "__main__":
    main()
