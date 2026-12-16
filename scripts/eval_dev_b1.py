"""Plan B Gate B1 verification script: dev-only 3-seed evaluation + NVOS standard protocol + stats."""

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
from ifseg.eval.nvos_eval import eval_nvos_object
from ifseg.eval.runner import run_noc
from ifseg.eval.stats import bootstrap_ci, load_splits, paired_wilcoxon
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", default="experiments/20261217_b1_dev")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    splits = load_splits(args.splits)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = ("ray", "seed")
    results: dict = {"split": args.split, "seeds": args.seeds, "multiview": {}, "nvos": {}}

    # 1. Multi-view NoC on SPIn-NeRF & LERF-Mask (dev split, 3 seeds)
    for ds_name in ("spinnerf", "lerf_mask"):
        recs = {m: [] for m in methods}
        for s_name in splits[ds_name][args.split]:
            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
            feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)

            for obj in scene.objects:
                for seed in args.seeds:
                    for m in methods:
                        def _factory(f=feats, sc=secs, cr=m, td=tdir, d=ds):
                            s = InteractiveSession(
                                gs, scene, f, cfg=cfg.interact, mode="continuous",
                                feat_source="teacher", credit=cr, teacher_dir=td, downscale=d,
                            )
                            s.setup_seconds = lambda: float(sc)  # type: ignore[method-assign]
                            return s

                        r = run_noc(
                            _factory, scene, obj,
                            max_clicks=cfg.eval.max_clicks,
                            iou_thresholds=cfg.eval.iou_thresholds,
                            boundary_dilation=cfg.eval.boundary_dilation,
                            k_list=cfg.eval.k_list,
                            click_seed=seed,
                        )
                        if not r.get("skipped", False):
                            r["scene"] = s_name
                            r["object"] = obj.object_id
                            r["seed"] = seed
                            recs[m].append(r)

        # Aggregate per-object mean across seeds, then bootstrap CI & paired Wilcoxon across objects
        obj_keys = sorted({(r["scene"], r["object"]) for r in recs["ray"]})
        summary = {"n_objects": len(obj_keys), "n_runs": len(recs["ray"])}
        for metric_name, fn in [
            ("NoC@85", lambda r: float(r["noc"]["0.85"])),
            ("mIoU@1", lambda r: float(r["ious"][0]) * 100.0),
            ("mIoU@5", lambda r: float(r["ious"][min(4, len(r["ious"]) - 1)]) * 100.0),
            ("BIoU", lambda r: float(r["final_biou"]) * 100.0),
        ]:
            per_obj = {
                m: [float(np.mean([fn(r) for r in recs[m] if (r["scene"], r["object"]) == k])) for k in obj_keys]
                for m in methods
            }
            summary[metric_name] = {
                "ray": bootstrap_ci(per_obj["ray"]),
                "seed": bootstrap_ci(per_obj["seed"]),
                "wilcoxon_ray_vs_seed": paired_wilcoxon(per_obj["ray"], per_obj["seed"]),
            }
        results["multiview"][ds_name] = {"summary": summary, "records": recs}

    # 2. Standard NVOS protocol (reference scribbles -> target view IoU & Pixel Acc)
    nvos_recs = {m: [] for m in methods}
    for s_name in splits["nvos"][args.split]:
        scene = load_scene("nvos", s_name)
        gs = GaussianModel.load(scene.gs_path, device="cuda")
        tdir = str(default_teacher_dir(scene.dataset, scene.name))
        extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
        ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
        feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)

        for seed in args.seeds:
            for m in methods:
                def _factory(f=feats, sc=secs, cr=m, td=tdir, d=ds):
                    s = InteractiveSession(
                        gs, scene, f, cfg=cfg.interact, mode="continuous",
                        feat_source="teacher", credit=cr, teacher_dir=td, downscale=d,
                    )
                    s.setup_seconds = lambda: float(sc)  # type: ignore[method-assign]
                    return s

                r = eval_nvos_object(_factory, scene, n_pos=10, n_neg=10, seed=seed, boundary_dilation=cfg.eval.boundary_dilation)
                nvos_recs[m].append(r)
                print(f"[NVOS/{s_name} s={seed}] {m:4s} IoU={r['iou']*100:5.2f}% Acc={r['pixel_acc']*100:5.2f}% BIoU={r['biou']*100:5.2f}%")

    nvos_summary = {"n_objects": len(splits["nvos"][args.split]), "n_runs": len(nvos_recs["ray"])}
    for metric_name, key in [("mIoU", "iou"), ("PixelAcc", "pixel_acc"), ("BIoU", "biou")]:
        per_obj = {
            m: [float(np.mean([r[key] * 100.0 for r in nvos_recs[m] if r["scene"] == s])) for s in splits["nvos"][args.split]]
            for m in methods
        }
        nvos_summary[metric_name] = {
            "ray": bootstrap_ci(per_obj["ray"]),
            "seed": bootstrap_ci(per_obj["seed"]),
            "wilcoxon_ray_vs_seed": paired_wilcoxon(per_obj["ray"], per_obj["seed"]),
        }
    results["nvos"] = {"summary": nvos_summary, "records": nvos_recs}

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write concise Markdown report
    lines = [
        f"# Plan B Gate B1 评测报告（split=`{args.split}`, seeds=`{args.seeds}`）",
        "",
        "## 1. 多视图 NoC（3-seed 均值 ± 95% Bootstrap CI & 配对 Wilcoxon p 值）",
        "",
        "| Dataset | Metric | Ours (`ray`) | `seed` | Δ (ray - seed) | Wilcoxon p |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ds_name in ("spinnerf", "lerf_mask"):
        s = results["multiview"][ds_name]["summary"]
        for mn in ("NoC@85", "mIoU@1", "mIoU@5", "BIoU"):
            r_ci = s[mn]["ray"]
            s_ci = s[mn]["seed"]
            w = s[mn]["wilcoxon_ray_vs_seed"]
            lines.append(
                f"| {ds_name} (n={s['n_objects']}) | {mn} | "
                f"{r_ci['mean']:.2f} [{r_ci['ci_low']:.2f}, {r_ci['ci_high']:.2f}] | "
                f"{s_ci['mean']:.2f} [{s_ci['ci_low']:.2f}, {s_ci['ci_high']:.2f}] | "
                f"{w['mean_diff']:+.2f} | {w['p_value']:.4f} |"
            )

    lines += [
        "",
        "## 2. NVOS 标准协议（参考视图 10 正 + 10 负 scribble 点击 → 目标视图评测）",
        "",
        "| Metric | Ours (`ray`) | `seed` | Δ (ray - seed) | Wilcoxon p |",
        "|---|---:|---:|---:|---:|",
    ]
    ns = results["nvos"]["summary"]
    for mn in ("mIoU", "PixelAcc", "BIoU"):
        r_ci = ns[mn]["ray"]
        s_ci = ns[mn]["seed"]
        w = ns[mn]["wilcoxon_ray_vs_seed"]
        lines.append(
            f"| {mn} (n={ns['n_objects']}) | "
            f"{r_ci['mean']:.2f} [{r_ci['ci_low']:.2f}, {r_ci['ci_high']:.2f}] | "
            f"{s_ci['mean']:.2f} [{s_ci['ci_low']:.2f}, {s_ci['ci_high']:.2f}] | "
            f"{w['mean_diff']:+.2f} | {w['p_value']:.4f} |"
        )

    report_text = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
