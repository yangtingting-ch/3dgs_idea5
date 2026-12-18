"""Plan B Gate B3 3-seed dev verification: DenseRay(k=10) vs DenseRay(k=0) vs FlashSplat with CI & Wilcoxon."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ifseg.baselines import FlashSplatBaseline
from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.nvos_eval import eval_nvos_object
from ifseg.eval.runner import run_noc
from ifseg.eval.stats import bootstrap_ci, load_splits, paired_wilcoxon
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", default="experiments/20261218_b3_gate")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    splits = load_splits(args.splits)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = ("ours_b3_k10", "ablation_k0", "flashsplat")
    cfg_k10 = DenseRayCfg(kappa=10.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True)
    cfg_k0 = DenseRayCfg(kappa=0.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True)

    results: dict = {"split": "dev", "seeds": args.seeds, "multiview": {}, "nvos": {}}

    for ds_name in ("spinnerf", "lerf_mask"):
        recs = {m: [] for m in methods}
        for s_name in splits[ds_name]["dev"]:
            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
            feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)
            shared_topk: dict = {}

            for obj in scene.objects:
                for seed in args.seeds:
                    for m in methods:
                        if m == "ours_b3_k10":
                            def _f(fl=feats, sc=secs, td=tdir, d=ds):
                                s = DenseRaySession(gs, scene, fl, cfg=cfg_k10, downscale=d, teacher_dir=td, setup_sec=sc)
                                s._view_topk_cache = shared_topk
                                return s
                        elif m == "ablation_k0":
                            def _f(fl=feats, sc=secs, td=tdir, d=ds):
                                s = DenseRaySession(gs, scene, fl, cfg=cfg_k0, downscale=d, teacher_dir=td, setup_sec=sc)
                                s._view_topk_cache = shared_topk
                                return s
                        else:
                            def _f(d=ds):
                                return FlashSplatBaseline(gs, scene, downscale=d, slackness=0.0)

                        r = run_noc(
                            _f, scene, obj,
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

        obj_keys = sorted({(r["scene"], r["object"]) for r in recs["ours_b3_k10"]})
        summary = {"n_objects": len(obj_keys), "n_runs": len(recs["ours_b3_k10"])}
        for mn, fn in [
            ("NoC@85", lambda r: float(r["noc"]["0.85"])),
            ("mIoU@1", lambda r: float(r["ious"][0]) * 100.0),
            ("mIoU@5", lambda r: float(r["ious"][min(4, len(r["ious"]) - 1)]) * 100.0),
            ("BIoU", lambda r: float(r["final_biou"]) * 100.0),
        ]:
            per_obj = {
                m: [float(np.mean([fn(r) for r in recs[m] if (r["scene"], r["object"]) == k])) for k in obj_keys]
                for m in methods
            }
            summary[mn] = {
                **{m: bootstrap_ci(per_obj[m]) for m in methods},
                "wilcoxon_b3_vs_k0": paired_wilcoxon(per_obj["ours_b3_k10"], per_obj["ablation_k0"]),
                "wilcoxon_b3_vs_flashsplat": paired_wilcoxon(per_obj["ours_b3_k10"], per_obj["flashsplat"]),
            }
        results["multiview"][ds_name] = {"summary": summary, "records": recs}

    # NVOS dev (3 seeds)
    nvos_recs = {m: [] for m in methods}
    for s_name in splits["nvos"]["dev"]:
        scene = load_scene("nvos", s_name)
        gs = GaussianModel.load(scene.gs_path, device="cuda")
        tdir = str(default_teacher_dir(scene.dataset, scene.name))
        extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
        ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
        feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)
        shared_topk = {}
        for seed in args.seeds:
            for m in methods:
                if m == "ours_b3_k10":
                    def _f(fl=feats, sc=secs, td=tdir, d=ds):
                        s = DenseRaySession(gs, scene, fl, cfg=cfg_k10, downscale=d, teacher_dir=td, setup_sec=sc)
                        s._view_topk_cache = shared_topk
                        return s
                elif m == "ablation_k0":
                    def _f(fl=feats, sc=secs, td=tdir, d=ds):
                        s = DenseRaySession(gs, scene, fl, cfg=cfg_k0, downscale=d, teacher_dir=td, setup_sec=sc)
                        s._view_topk_cache = shared_topk
                        return s
                else:
                    def _f(d=ds):
                        return FlashSplatBaseline(gs, scene, downscale=d, slackness=0.0)
                nvos_recs[m].append(
                    eval_nvos_object(_f, scene, n_pos=10, n_neg=10, seed=seed, boundary_dilation=cfg.eval.boundary_dilation)
                )

    nvos_summary = {"n_objects": len(splits["nvos"]["dev"]), "n_runs": len(nvos_recs["ours_b3_k10"])}
    for mn, key in [("mIoU", "iou"), ("PixelAcc", "pixel_acc"), ("BIoU", "biou")]:
        per_obj = {
            m: [float(np.mean([r[key] * 100.0 for r in nvos_recs[m] if r["scene"] == s])) for s in splits["nvos"]["dev"]]
            for m in methods
        }
        nvos_summary[mn] = {
            **{m: bootstrap_ci(per_obj[m]) for m in methods},
            "wilcoxon_b3_vs_k0": paired_wilcoxon(per_obj["ours_b3_k10"], per_obj["ablation_k0"]),
            "wilcoxon_b3_vs_flashsplat": paired_wilcoxon(per_obj["ours_b3_k10"], per_obj["flashsplat"]),
        }
    results["nvos"] = {"summary": nvos_summary, "records": nvos_recs}

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        f"# Plan B Gate B3 3-Seed `dev` 统计验证报告（seeds=`{args.seeds}`）",
        "",
        "| Dataset | Metric | Ours B3 (`k=10`) | Ablation (`k=0`) | FlashSplat | Δ vs FlashSplat (p) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ds_name in ("spinnerf", "lerf_mask"):
        s = results["multiview"][ds_name]["summary"]
        for mn in ("NoC@85", "mIoU@1", "mIoU@5", "BIoU"):
            b3 = s[mn]["ours_b3_k10"]
            k0 = s[mn]["ablation_k0"]
            fs = s[mn]["flashsplat"]
            wf = s[mn]["wilcoxon_b3_vs_flashsplat"]
            lines.append(
                f"| {ds_name} (n={s['n_objects']}) | {mn} | "
                f"{b3['mean']:.2f} [{b3['ci_low']:.2f}, {b3['ci_high']:.2f}] | "
                f"{k0['mean']:.2f} | {fs['mean']:.2f} | {wf['mean_diff']:+.2f} (p={wf['p_value']:.3f}) |"
            )
    ns = results["nvos"]["summary"]
    for mn in ("mIoU", "PixelAcc", "BIoU"):
        b3 = ns[mn]["ours_b3_k10"]
        k0 = ns[mn]["ablation_k0"]
        fs = ns[mn]["flashsplat"]
        wf = ns[mn]["wilcoxon_b3_vs_flashsplat"]
        lines.append(
            f"| nvos (n={ns['n_objects']}) | {mn} | "
            f"{b3['mean']:.2f} [{b3['ci_low']:.2f}, {b3['ci_high']:.2f}] | "
            f"{k0['mean']:.2f} | {fs['mean']:.2f} | {wf['mean_diff']:+.2f} (p={wf['p_value']:.3f}) |"
        )

    rep = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(rep, encoding="utf-8")
    print("\n" + rep)


if __name__ == "__main__":
    main()
