"""Plan B Gate B4: held-out test-split benchmark (26 objects), 3-seed stats, and failure analysis."""

from __future__ import annotations

import argparse
import csv
import gc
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
from ifseg.eval.stats import bootstrap_ci, load_splits, paired_wilcoxon
from ifseg.gs.model import GaussianModel
from ifseg.interact.dense_ray import DenseRayCfg, DenseRaySession
from ifseg.interact.session import InteractiveSession
from ifseg.lift.ludvig import lift_ludvig_features
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache

SIBLING_TEST_OBJECTS = {
    ("lerf_mask", "figurines", "green apple"),
    ("lerf_mask", "figurines", "red apple"),
    ("lerf_mask", "figurines", "green toy chair"),
    ("lerf_mask", "figurines", "red toy chair"),
}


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
    parser.add_argument("--out", default="experiments/20261220_b4_test")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    splits = load_splits(args.splits)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fast methods run 3 seeds for CI & Wilcoxon; heavy baselines (sam2_prop, ludvig_official) run seed 0
    fast_methods = ("ours_b3", "ablation_k0", "ablation_noprior", "ours_v2", "flashsplat")
    heavy_methods = ("ludvig_official", "sam2_prop")
    all_methods = fast_methods + heavy_methods

    cfg_b3 = DenseRayCfg(kappa=10.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True)
    cfg_k0 = DenseRayCfg(kappa=0.0, prior_strength=2.0, use_semantic_prior=True, use_spatial_feats=True)
    cfg_np = DenseRayCfg(kappa=10.0, prior_strength=0.0, use_semantic_prior=False)

    results: dict = {
        "split": "test",
        "seeds_fast": args.seeds,
        "seeds_heavy": [0],
        "multiview": {},
        "nvos": {},
    }

    def _make_factory(m: str, gs, scene, feats, secs, tdir, ds, shared_topk, lud_holder, sam_holder):
        if m == "ours_b3":
            def _f():
                s = DenseRaySession(gs, scene, feats, cfg=cfg_b3, downscale=ds, teacher_dir=tdir, setup_sec=secs)
                s._view_topk_cache = shared_topk
                return s
            return _f
        if m == "ablation_k0":
            def _f():
                s = DenseRaySession(gs, scene, feats, cfg=cfg_k0, downscale=ds, teacher_dir=tdir, setup_sec=secs)
                s._view_topk_cache = shared_topk
                return s
            return _f
        if m == "ablation_noprior":
            def _f():
                s = DenseRaySession(gs, scene, feats, cfg=cfg_np, downscale=ds, teacher_dir=tdir, setup_sec=secs)
                s._view_topk_cache = shared_topk
                return s
            return _f
        if m == "ours_v2":
            def _f():
                s = InteractiveSession(
                    gs, scene, feats, cfg=cfg.interact, mode="continuous",
                    feat_source="teacher", credit="ray", teacher_dir=tdir, downscale=ds,
                )
                s.setup_seconds = lambda: float(secs)  # type: ignore[method-assign]
                return s
            return _f
        if m == "flashsplat":
            return lambda: FlashSplatBaseline(gs, scene, downscale=ds, slackness=0.0)
        if m == "ludvig_official":
            if lud_holder[0] is None:
                b = LUDVIGOfficialBaseline(gs, scene, feats, setup_sec=secs, downscale=ds)
                b._ensure_knn()
                lud_holder[0] = b
            return lambda: lud_holder[0]
        if m == "sam2_prop":
            if sam_holder[0] is None:
                sam_holder[0] = SAM2PropBaseline(gs, scene, downscale=ds, max_frames=20, slackness=0.0)
            return lambda: sam_holder[0]
        raise ValueError(m)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. SPIn-NeRF test (7 scenes) & LERF-Mask test (2 scenes, 13 multi-view objects)
    for ds_name in ("spinnerf", "lerf_mask"):
        recs = {m: [] for m in all_methods}
        for s_name in splits[ds_name]["test"]:
            ckpt_p = ckpt_dir / f"{ds_name}_{s_name}.json"
            if ckpt_p.exists():
                cached = json.loads(ckpt_p.read_text(encoding="utf-8"))
                for m in all_methods:
                    recs[m].extend(cached.get(m, []))
                print(f"[RESUME] Loaded cached {ds_name}/{s_name}")
                continue

            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
            feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)

            scene_recs = {m: [] for m in all_methods}
            shared_topk: dict = {}
            lud_holder: list = [None]
            sam_holder: list = [None]

            for obj in scene.objects:
                for m in all_methods:
                    if m == "ours_v2":
                        shared_topk.clear()
                        torch.cuda.empty_cache()
                    if m == "sam2_prop":
                        lud_holder[0] = None
                        torch.cuda.empty_cache()
                    m_seeds = args.seeds if m in fast_methods else [0]
                    factory = _make_factory(m, gs, scene, feats, secs, tdir, ds, shared_topk, lud_holder, sam_holder)
                    for seed in m_seeds:
                        r = run_noc(
                            factory, scene, obj,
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
                            scene_recs[m].append(r)
                            recs[m].append(r)
                            if seed == 0:
                                print(f"[{ds_name}/{s_name}:{obj.object_id}] {m:16s} NoC85={r['noc']['0.85']:2d} mIoU@1={r['ious'][0]*100:5.1f}% mIoU@5={r['ious'][min(4,len(r['ious'])-1)]*100:5.1f}% BIoU={r['final_biou']*100:5.1f}%")
                    torch.cuda.empty_cache()

            ckpt_p.write_text(json.dumps(scene_recs, indent=2), encoding="utf-8")
            shared_topk.clear()
            lud_holder[0] = None
            sam_holder[0] = None
            del gs, feats
            gc.collect()
            torch.cuda.empty_cache()

        obj_keys = sorted({(r["scene"], r["object"]) for r in recs["ours_b3"]})
        summary = {"n_objects": len(obj_keys)}
        for mn, fn in [
            ("NoC@85", lambda r: float(r["noc"]["0.85"])),
            ("NoC@90", lambda r: float(r["noc"]["0.90"])),
            ("mIoU@1", lambda r: float(r["ious"][0]) * 100.0),
            ("mIoU@3", lambda r: float(r["ious"][min(2, len(r["ious"]) - 1)]) * 100.0),
            ("mIoU@5", lambda r: float(r["ious"][min(4, len(r["ious"]) - 1)]) * 100.0),
            ("BIoU", lambda r: float(r["final_biou"]) * 100.0),
        ]:
            per_obj = {
                m: [float(np.mean([fn(r) for r in recs[m] if (r["scene"], r["object"]) == k])) for k in obj_keys]
                for m in all_methods
            }
            summary[mn] = {
                **{m: bootstrap_ci(per_obj[m]) for m in all_methods},
                "wilcoxon_b3_vs_k0": paired_wilcoxon(per_obj["ours_b3"], per_obj["ablation_k0"]),
                "wilcoxon_b3_vs_noprior": paired_wilcoxon(per_obj["ours_b3"], per_obj["ablation_noprior"]),
                "wilcoxon_b3_vs_v2": paired_wilcoxon(per_obj["ours_b3"], per_obj["ours_v2"]),
                "wilcoxon_b3_vs_flashsplat": paired_wilcoxon(per_obj["ours_b3"], per_obj["flashsplat"]),
                "wilcoxon_b3_vs_sam2_prop": paired_wilcoxon(per_obj["ours_b3"], per_obj["sam2_prop"]),
            }
        # Also record per-method latency P50/P95
        summary["latency_ms"] = {
            m: {
                "p50": float(np.percentile([x for r in recs[m] for x in r["latencies_ms"]], 50)),
                "p95": float(np.percentile([x for r in recs[m] for x in r["latencies_ms"]], 95)),
            }
            for m in all_methods
        }
        results["multiview"][ds_name] = {"summary": summary, "records": recs}

    # 2. NVOS test (6 objects)
    nvos_recs = {m: [] for m in all_methods}
    for s_name in splits["nvos"]["test"]:
        ckpt_p = ckpt_dir / f"nvos_{s_name}.json"
        if ckpt_p.exists():
            cached = json.loads(ckpt_p.read_text(encoding="utf-8"))
            for m in all_methods:
                nvos_recs[m].extend(cached.get(m, []))
            print(f"[RESUME] Loaded cached nvos/{s_name}")
            continue

        scene = load_scene("nvos", s_name)
        gs = GaussianModel.load(scene.gs_path, device="cuda")
        tdir = str(default_teacher_dir(scene.dataset, scene.name))
        extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
        ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
        feats, secs = _load_or_lift(gs, scene, cfg, ds, tdir)

        scene_recs = {m: [] for m in all_methods}
        shared_topk = {}
        lud_holder = [None]
        sam_holder = [None]

        for m in all_methods:
            if m == "ours_v2":
                shared_topk.clear()
                torch.cuda.empty_cache()
            if m == "sam2_prop":
                lud_holder[0] = None
                torch.cuda.empty_cache()
            m_seeds = args.seeds if m in fast_methods else [0]
            factory = _make_factory(m, gs, scene, feats, secs, tdir, ds, shared_topk, lud_holder, sam_holder)
            n_pts = 5 if m == "sam2_prop" else 10
            for seed in m_seeds:
                r = eval_nvos_object(factory, scene, n_pos=n_pts, n_neg=n_pts, seed=seed, boundary_dilation=cfg.eval.boundary_dilation)
                scene_recs[m].append(r)
                nvos_recs[m].append(r)
                if seed == 0:
                    print(f"[NVOS/{s_name}] {m:16s} IoU={r['iou']*100:5.2f}% Acc={r['pixel_acc']*100:5.2f}% BIoU={r['biou']*100:5.2f}%")
            torch.cuda.empty_cache()

        ckpt_p.write_text(json.dumps(scene_recs, indent=2), encoding="utf-8")
        shared_topk.clear()
        lud_holder[0] = None
        sam_holder[0] = None
        del gs, feats
        gc.collect()
        torch.cuda.empty_cache()

    nvos_scenes = splits["nvos"]["test"]
    nvos_summary = {"n_objects": len(nvos_scenes)}
    for mn, key in [("mIoU", "iou"), ("PixelAcc", "pixel_acc"), ("BIoU", "biou")]:
        per_obj = {
            m: [float(np.mean([r[key] * 100.0 for r in nvos_recs[m] if r["scene"] == s])) for s in nvos_scenes]
            for m in all_methods
        }
        nvos_summary[mn] = {
            **{m: bootstrap_ci(per_obj[m]) for m in all_methods},
            "wilcoxon_b3_vs_k0": paired_wilcoxon(per_obj["ours_b3"], per_obj["ablation_k0"]),
            "wilcoxon_b3_vs_noprior": paired_wilcoxon(per_obj["ours_b3"], per_obj["ablation_noprior"]),
            "wilcoxon_b3_vs_v2": paired_wilcoxon(per_obj["ours_b3"], per_obj["ours_v2"]),
            "wilcoxon_b3_vs_flashsplat": paired_wilcoxon(per_obj["ours_b3"], per_obj["flashsplat"]),
            "wilcoxon_b3_vs_sam2_prop": paired_wilcoxon(per_obj["ours_b3"], per_obj["sam2_prop"]),
        }
    nvos_summary["latency_ms"] = {
        m: {
            "p50": float(np.percentile([x for r in nvos_recs[m] for x in r["latencies_ms"]], 50)),
            "p95": float(np.percentile([x for r in nvos_recs[m] for x in r["latencies_ms"]], 95)),
        }
        for m in all_methods
    }
    results["nvos"] = {"summary": nvos_summary, "records": nvos_recs}

    # 3. Pre-registered failure & sibling-object statistics (on ours_b3 3-seed per-object mean)
    failed_objs = []
    sibling_fails = []
    total_objs = 0
    for ds_name in ("spinnerf", "lerf_mask"):
        recs_b3 = results["multiview"][ds_name]["records"]["ours_b3"]
        for s_name, oid in sorted({(r["scene"], r["object"]) for r in recs_b3}):
            total_objs += 1
            mean_iou = float(np.mean([r["final_iou"] for r in recs_b3 if r["scene"] == s_name and r["object"] == oid]))
            is_sib = (ds_name, s_name, oid) in SIBLING_TEST_OBJECTS
            if mean_iou < 0.85:
                entry = {"dataset": ds_name, "scene": s_name, "object": oid, "mean_final_iou": round(mean_iou * 100, 2), "is_sibling": is_sib}
                failed_objs.append(entry)
                if is_sib:
                    sibling_fails.append(entry)
    for s_name in nvos_scenes:
        total_objs += 1
        mean_iou = float(np.mean([r["iou"] for r in nvos_recs["ours_b3"] if r["scene"] == s_name]))
        if mean_iou < 0.85:
            failed_objs.append({"dataset": "nvos", "scene": s_name, "object": s_name, "mean_final_iou": round(mean_iou * 100, 2), "is_sibling": False})

    fail_stats = {
        "total_test_objects": total_objs,
        "fail_iou85_count": len(failed_objs),
        "fail_iou85_rate_pct": round(len(failed_objs) / max(1, total_objs) * 100.0, 2),
        "sibling_total": len(SIBLING_TEST_OBJECTS),
        "sibling_fail_count": len(sibling_fails),
        "sibling_fail_rate_pct": round(len(sibling_fails) / max(1, len(SIBLING_TEST_OBJECTS)) * 100.0, 2),
        "failed_objects": failed_objs,
    }
    (out_dir / "failure_stats.json").write_text(json.dumps(fail_stats, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 4. Write Markdown & CSV tables
    cols = ["Dataset", "Method", "n", "NoC@85", "NoC@90", "mIoU@1", "mIoU@3", "mIoU@5", "BIoU", "P50(ms)"]
    md = [
        "# Plan B Gate B4 封闭 `test` 集主表与消融报告（26 个测试对象）",
        "",
        "## 1. 多视图 NoC（SPIn-NeRF test n=7 & LERF-Mask test n=13）",
        "",
        "| " + " | ".join(cols) + " |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = [cols]
    for ds_name in ("spinnerf", "lerf_mask"):
        s = results["multiview"][ds_name]["summary"]
        for m in all_methods:
            row = [
                ds_name, m, str(s["n_objects"]),
                f"{s['NoC@85'][m]['mean']:.2f}",
                f"{s['NoC@90'][m]['mean']:.2f}",
                f"{s['mIoU@1'][m]['mean']:.2f}",
                f"{s['mIoU@3'][m]['mean']:.2f}",
                f"{s['mIoU@5'][m]['mean']:.2f}",
                f"{s['BIoU'][m]['mean']:.2f}",
                f"{s['latency_ms'][m]['p50']:.1f}",
            ]
            md.append("| " + " | ".join(row) + " |")
            csv_rows.append(row)

    md += [
        "",
        "## 2. NVOS test 标准协议（n=6）",
        "",
        "| Method | n | mIoU ↑ | PixelAcc ↑ | BIoU ↑ | P50(ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ns = results["nvos"]["summary"]
    for m in all_methods:
        md.append(
            f"| {m} | {ns['n_objects']} | {ns['mIoU'][m]['mean']:.2f} [{ns['mIoU'][m]['ci_low']:.2f}, {ns['mIoU'][m]['ci_high']:.2f}] | "
            f"{ns['PixelAcc'][m]['mean']:.2f} | {ns['BIoU'][m]['mean']:.2f} | {ns['latency_ms'][m]['p50']:.1f} |"
        )

    md += [
        "",
        "## 3. 配对 Wilcoxon 检验（`ours_b3` vs 消融与基线）",
        "",
        "| Dataset | Metric | vs `k=0` Δ (p) | vs `noprior` Δ (p) | vs `ours_v2` Δ (p) | vs `flashsplat` Δ (p) | vs `sam2_prop` Δ (p) |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds_name in ("spinnerf", "lerf_mask"):
        s = results["multiview"][ds_name]["summary"]
        for mn in ("NoC@85", "mIoU@1", "mIoU@5", "BIoU"):
            def _fmt(k):
                w = s[mn][k]
                return f"{w['mean_diff']:+.2f} (p={w['p_value']:.4f})"
            md.append(
                f"| {ds_name} | {mn} | {_fmt('wilcoxon_b3_vs_k0')} | {_fmt('wilcoxon_b3_vs_noprior')} | "
                f"{_fmt('wilcoxon_b3_vs_v2')} | {_fmt('wilcoxon_b3_vs_flashsplat')} | {_fmt('wilcoxon_b3_vs_sam2_prop')} |"
            )
    for mn in ("mIoU", "BIoU"):
        def _fmt_n(k):
            w = ns[mn][k]
            return f"{w['mean_diff']:+.2f} (p={w['p_value']:.4f})"
        md.append(
            f"| nvos | {mn} | {_fmt_n('wilcoxon_b3_vs_k0')} | {_fmt_n('wilcoxon_b3_vs_noprior')} | "
            f"{_fmt_n('wilcoxon_b3_vs_v2')} | {_fmt_n('wilcoxon_b3_vs_flashsplat')} | {_fmt_n('wilcoxon_b3_vs_sam2_prop')} |"
        )

    md += [
        "",
        f"## 4. 失败案例与同卵物体统计（事前标准）",
        "",
        f"- 总测试对象：{fail_stats['total_test_objects']}，未达 IoU 85%：{fail_stats['fail_iou85_count']}（`{fail_stats['fail_iou85_rate_pct']}%`）。",
        f"- 事前登记同卵物体：{fail_stats['sibling_total']}，同卵失败数：{fail_stats['sibling_fail_count']}（`{fail_stats['sibling_fail_rate_pct']}%`）。",
    ]

    rep = "\n".join(md) + "\n"
    (out_dir / "table_test.md").write_text(rep, encoding="utf-8")
    with (out_dir / "table_test.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)
    print("\n" + rep)


if __name__ == "__main__":
    main()
