"""Plan B Gate B2 evaluation: official LUDVIG, FlashSplat, SAM2Prop, and Ours on locked dev split."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ifseg.baselines import FlashSplatBaseline, LUDVIGOfficialBaseline, SAM2PropBaseline
from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.nvos_eval import eval_nvos_object
from ifseg.eval.runner import run_noc
from ifseg.eval.stats import load_splits
from ifseg.gs.model import GaussianModel
from ifseg.interact.session import InteractiveSession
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
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--methods", nargs="+", default=["ours_v2", "ludvig_official", "flashsplat", "sam2_prop"])
    parser.add_argument("--max-clicks", type=int, default=20)
    parser.add_argument("--out", default="experiments/20261217_b2_dev")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    splits = load_splits(args.splits)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {"split": args.split, "methods": args.methods, "multiview": {}, "nvos": {}}

    def _make_factory(m_name: str, gs, scene, feats, secs, tdir, ds):
        if m_name == "ours_v2":
            def _f():
                s = InteractiveSession(
                    gs, scene, feats, cfg=cfg.interact, mode="continuous",
                    feat_source="teacher", credit="ray", teacher_dir=tdir, downscale=ds,
                )
                s.setup_seconds = lambda: float(secs)  # type: ignore[method-assign]
                return s
            return _f
        if m_name == "ludvig_official":
            # Build kNN once per scene and share across objects
            base = LUDVIGOfficialBaseline(gs, scene, feats, setup_sec=secs, downscale=ds)
            base._ensure_knn()
            return lambda: base
        if m_name == "flashsplat":
            return lambda: FlashSplatBaseline(gs, scene, downscale=ds, slackness=0.0)
        if m_name == "sam2_prop":
            base = SAM2PropBaseline(gs, scene, downscale=ds, max_frames=20, slackness=0.0)
            return lambda: base
        raise ValueError(m_name)

    # 1. Multi-view NoC on SPIn-NeRF & LERF-Mask dev
    for ds_name in ("spinnerf", "lerf_mask"):
        recs = {m: [] for m in args.methods}
        for s_name in splits[ds_name][args.split]:
            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
            feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)

            factories = {m: _make_factory(m, gs, scene, feats, secs, tdir, ds) for m in args.methods}
            for obj in scene.objects:
                for m in args.methods:
                    r = run_noc(
                        factories[m], scene, obj,
                        max_clicks=args.max_clicks,
                        iou_thresholds=cfg.eval.iou_thresholds,
                        boundary_dilation=cfg.eval.boundary_dilation,
                        k_list=cfg.eval.k_list,
                        click_seed=0,
                    )
                    r["scene"] = s_name
                    r["object"] = obj.object_id
                    recs[m].append(r)
                    if not r.get("skipped", False):
                        print(f"[{ds_name}/{s_name}:{obj.object_id}] {m:15s} NoC85={r['noc']['0.85']:2d} mIoU@1={r['ious'][0]*100:5.1f}% IoU={r['final_iou']*100:5.1f}% BIoU={r['final_biou']*100:5.1f}%")
        results["multiview"][ds_name] = {
            "summary": {m: _summarize_mv(recs[m]) for m in args.methods},
            "records": recs,
        }

    # 2. Standard NVOS on dev
    nvos_recs = {m: [] for m in args.methods}
    for s_name in splits["nvos"][args.split]:
        scene = load_scene("nvos", s_name)
        gs = GaussianModel.load(scene.gs_path, device="cuda")
        tdir = str(default_teacher_dir(scene.dataset, scene.name))
        extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
        ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
        feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)

        factories = {m: _make_factory(m, gs, scene, feats, secs, tdir, ds) for m in args.methods}
        for m in args.methods:
            # For SAM2Prop on NVOS, use 5 pos + 5 neg scribble points (all on ref_cam) to keep propagation fast
            n_pts = 5 if m == "sam2_prop" else 10
            r = eval_nvos_object(factories[m], scene, n_pos=n_pts, n_neg=n_pts, seed=0, boundary_dilation=cfg.eval.boundary_dilation)
            nvos_recs[m].append(r)
            print(f"[NVOS/{s_name}] {m:15s} IoU={r['iou']*100:5.2f}% Acc={r['pixel_acc']*100:5.2f}% BIoU={r['biou']*100:5.2f}%")

    results["nvos"] = {
        "summary": {m: _summarize_nvos(nvos_recs[m]) for m in args.methods},
        "records": nvos_recs,
    }

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Plan B Gate B2 基线评测报告（split=`{args.split}`）",
        "",
        "## 1. 多视图 NoC（SPIn-NeRF dev & LERF-Mask dev）",
        "",
        "| Dataset | Method | n | NoC@85 ↓ | NoC@90 ↓ | mIoU@1 ↑ | mIoU@3 ↑ | mIoU@5 ↑ | BIoU ↑ | P50 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_name in ("spinnerf", "lerf_mask"):
        for m in args.methods:
            s = results["multiview"][ds_name]["summary"][m]
            lines.append(
                f"| {ds_name} | {m} | {s['n_eval']} | {s['NoC@85']:.2f} | {s['NoC@90']:.2f} | "
                f"{s['mIoU@1']:.2f} | {s['mIoU@3']:.2f} | {s['mIoU@5']:.2f} | {s['BIoU']:.2f} | {s['P50_ms']:.1f} |"
            )

    lines += [
        "",
        "## 2. NVOS 标准协议（NVOS dev: fern, flower）",
        "",
        "| Method | n | mIoU ↑ | PixelAcc ↑ | BIoU ↑ | P50 (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in args.methods:
        s = results["nvos"]["summary"][m]
        lines.append(
            f"| {m} | {s['n_eval']} | {s['mIoU']:.2f} | {s['PixelAcc']:.2f} | {s['BIoU']:.2f} | {s['P50_ms']:.1f} |"
        )

    rep = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(rep, encoding="utf-8")
    print("\n" + rep)


if __name__ == "__main__":
    main()
