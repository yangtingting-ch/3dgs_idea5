"""Gate F3: Zero-shot cross-dataset evaluation on frozen B4 test split (26 objects)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.nvos_eval import eval_nvos_object
from ifseg.eval.runner import run_noc
from ifseg.eval.stats import bootstrap_ci, load_splits
from ifseg.feedforward.session import FeedForward3DGSSession, FeedForwardSessionCfg
from ifseg.gs.model import GaussianModel

SIBLING_TEST_OBJECTS = {
    ("lerf_mask", "figurines", "green apple"),
    ("lerf_mask", "figurines", "red apple"),
    ("lerf_mask", "figurines", "green toy chair"),
    ("lerf_mask", "figurines", "red toy chair"),
}


def _agg_multiview(records: list[dict]) -> dict:
    if not records:
        return {}
    by_obj: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        by_obj.setdefault((r["scene"], r["object"]), []).append(r)
    noc85 = [float(np.mean([x["noc"]["0.85"] for x in v])) for v in by_obj.values()]
    noc90 = [float(np.mean([x["noc"]["0.90"] for x in v])) for v in by_obj.values()]
    m1 = [float(np.mean([x["ious"][0] for x in v])) * 100.0 for v in by_obj.values()]
    m3 = [float(np.mean([x["ious"][min(2, len(x["ious"]) - 1)] for x in v])) * 100.0 for v in by_obj.values()]
    m5 = [float(np.mean([x["ious"][min(4, len(x["ious"]) - 1)] for x in v])) * 100.0 for v in by_obj.values()]
    biou = [float(np.mean([x["final_biou"] for x in v])) * 100.0 for v in by_obj.values()]
    all_lat = [t for r in records for t in r.get("latencies_ms", [])]
    ci85 = bootstrap_ci(noc85)
    return {
        "n_objects": len(by_obj),
        "NoC@85": round(float(np.mean(noc85)), 2),
        "NoC@85_ci": [round(ci85["ci_low"], 2), round(ci85["ci_high"], 2)],
        "NoC@90": round(float(np.mean(noc90)), 2),
        "mIoU@1": round(float(np.mean(m1)), 2),
        "mIoU@3": round(float(np.mean(m3)), 2),
        "mIoU@5": round(float(np.mean(m5)), 2),
        "BIoU": round(float(np.mean(biou)), 2),
        "P50_ms": round(float(np.percentile(all_lat, 50)) if all_lat else 0.0, 1),
    }


def _agg_nvos(records: list[dict]) -> dict:
    if not records:
        return {}
    by_obj: dict[str, list[dict]] = {}
    for r in records:
        by_obj.setdefault(r["scene"], []).append(r)
    miou = [float(np.mean([x["iou"] for x in v])) * 100.0 for v in by_obj.values()]
    acc = [float(np.mean([x["pixel_acc"] for x in v])) * 100.0 for v in by_obj.values()]
    biou = [float(np.mean([x["biou"] for x in v])) * 100.0 for v in by_obj.values()]
    all_lat = [t for r in records for t in r.get("latencies_ms", [])]
    ci_m = bootstrap_ci(miou)
    return {
        "n_objects": len(by_obj),
        "mIoU": round(float(np.mean(miou)), 2),
        "mIoU_ci": [round(ci_m["ci_low"], 2), round(ci_m["ci_high"], 2)],
        "PixelAcc": round(float(np.mean(acc)), 2),
        "BIoU": round(float(np.mean(biou)), 2),
        "P50_ms": round(float(np.percentile(all_lat, 50)) if all_lat else 0.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--split", default="test", choices=("dev", "test"))
    parser.add_argument("--decoder-ckpt", default="experiments/20261222_f2_decoder/best.pt")
    parser.add_argument("--vox-cache", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", default="experiments/20261222_f3_zeroshot")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    splits = load_splits(args.splits)
    cache_root = Path(os.environ.get("IFSEG_CACHE", "/data/ytt/idea5_cache"))
    vox_root = Path(args.vox_cache) if args.vox_cache else (cache_root / "scenesplat_zeroshot")
    out_dir = Path(args.out)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    decoder = FeedForward3DGSSession.load_decoder(args.decoder_ckpt, device="cuda")
    methods = ("ff_pure3d", "ff_guided2d")

    results: dict = {
        "split": args.split,
        "decoder_ckpt": str(args.decoder_ckpt),
        "seeds": args.seeds,
        "multiview": {},
        "nvos": {},
    }

    # 1. SPIn-NeRF & LERF-Mask
    for ds_name in ("spinnerf", "lerf_mask"):
        recs: dict[str, list[dict]] = {m: [] for m in methods}
        for s_name in splits[ds_name][args.split]:
            ckpt_p = ckpt_dir / f"{ds_name}_{s_name}.json"
            if ckpt_p.exists():
                cached = json.loads(ckpt_p.read_text(encoding="utf-8"))
                for m in methods:
                    recs[m].extend(cached.get(m, []))
                print(f"[RESUME] {ds_name}/{s_name}")
                continue

            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            vox_cache = torch.load(vox_root / ds_name / f"{s_name}.pt", map_location="cpu", weights_only=False)
            setup_sec = float(vox_cache.get("seconds", 0.0))
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

            scene_recs: dict[str, list[dict]] = {m: [] for m in methods}
            shared_topk: dict = {}
            for obj in scene.objects:
                for m in methods:
                    mode = "pure3d" if m == "ff_pure3d" else "guided2d"

                    def _factory(_mode=mode):
                        s = FeedForward3DGSSession(
                            gs,
                            scene,
                            decoder,
                            vox_cache,
                            cfg=FeedForwardSessionCfg(mode=_mode),
                            downscale=ds,
                            setup_sec=setup_sec,
                        )
                        s._view_topk_cache = shared_topk
                        return s

                    for seed in args.seeds:
                        r = run_noc(
                            _factory,
                            scene,
                            obj,
                            max_clicks=cfg.eval.max_clicks,
                            iou_thresholds=cfg.eval.iou_thresholds,
                            boundary_dilation=cfg.eval.boundary_dilation,
                            k_list=cfg.eval.k_list,
                            click_seed=seed,
                        )
                        if r.get("skipped", False):
                            continue
                        r["dataset"] = ds_name
                        r["scene"] = s_name
                        r["object"] = obj.object_id
                        r["seed"] = seed
                        scene_recs[m].append(r)
                        recs[m].append(r)
                        if seed == 0:
                            i5 = r["ious"][min(4, len(r["ious"]) - 1)] * 100.0
                            print(
                                f"[{ds_name}/{s_name}:{obj.object_id}] {m:12s} "
                                f"NoC85={r['noc']['0.85']:2d} mIoU@1={r['ious'][0]*100:5.1f}% "
                                f"mIoU@5={i5:5.1f}% BIoU={r['final_biou']*100:5.1f}%"
                            )
            ckpt_p.write_text(json.dumps(scene_recs, indent=2), encoding="utf-8")
            del gs, vox_cache, shared_topk
            gc.collect()
            torch.cuda.empty_cache()

        results["multiview"][ds_name] = {
            "summary": {m: _agg_multiview(recs[m]) for m in methods},
            "records": recs,
        }

    # 2. NVOS
    nvos_recs: dict[str, list[dict]] = {m: [] for m in methods}
    for s_name in splits["nvos"][args.split]:
        ckpt_p = ckpt_dir / f"nvos_{s_name}.json"
        if ckpt_p.exists():
            cached = json.loads(ckpt_p.read_text(encoding="utf-8"))
            for m in methods:
                nvos_recs[m].extend(cached.get(m, []))
            print(f"[RESUME] nvos/{s_name}")
            continue

        scene = load_scene("nvos", s_name)
        gs = GaussianModel.load(scene.gs_path, device="cuda")
        base_name = "horns" if s_name.startswith("horns") else s_name
        vox_cache = torch.load(vox_root / "nvos" / f"{base_name}.pt", map_location="cpu", weights_only=False)
        setup_sec = float(vox_cache.get("seconds", 0.0))
        ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

        scene_recs = {m: [] for m in methods}
        shared_topk = {}
        for m in methods:
            mode = "pure3d" if m == "ff_pure3d" else "guided2d"

            def _factory(_mode=mode):
                s = FeedForward3DGSSession(
                    gs,
                    scene,
                    decoder,
                    vox_cache,
                    cfg=FeedForwardSessionCfg(mode=_mode),
                    downscale=ds,
                    setup_sec=setup_sec,
                )
                s._view_topk_cache = shared_topk
                return s

            for seed in args.seeds:
                r = eval_nvos_object(
                    _factory,
                    scene,
                    n_pos=10,
                    n_neg=10,
                    seed=seed,
                    boundary_dilation=cfg.eval.boundary_dilation,
                )
                r["scene"] = s_name
                r["seed"] = seed
                scene_recs[m].append(r)
                nvos_recs[m].append(r)
                if seed == 0:
                    print(
                        f"[NVOS/{s_name}] {m:12s} "
                        f"IoU={r['iou']*100:5.2f}% Acc={r['pixel_acc']*100:5.2f}% BIoU={r['biou']*100:5.2f}%"
                    )
        ckpt_p.write_text(json.dumps(scene_recs, indent=2), encoding="utf-8")
        del gs, vox_cache, shared_topk
        gc.collect()
        torch.cuda.empty_cache()

    results["nvos"] = {
        "summary": {m: _agg_nvos(nvos_recs[m]) for m in methods},
        "records": nvos_recs,
    }

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Load frozen B4 CSV for direct comparison
    b4_csv = Path("experiments/20261220_b4_test/table_test.csv")
    b4_rows: list[dict] = []
    if b4_csv.exists():
        with open(b4_csv, "r", encoding="utf-8") as f:
            b4_rows = list(csv.DictReader(f))

    md_lines = [
        "# Gate F3: Zero-Shot Cross-Dataset Evaluation on Frozen B4 Test Split (26 Objects)",
        "",
        "Model trained **exclusively on ScanNet MCMC 3DGS (50 scenes)**, evaluated zero-shot on `SPIn-NeRF` (7), `LERF-Mask` (13), and `NVOS` (6) with 3-seed click perturbation (`seeds=[0,1,2]`).",
        "",
        "## 1. Multi-View Interactive Benchmarks (`SPIn-NeRF` & `LERF-Mask`)",
        "",
        "| Dataset | Method | NoC@85 ↓ | NoC@90 ↓ | mIoU@1 ↑ | mIoU@3 ↑ | mIoU@5 ↑ | BIoU ↑ | P50 (ms) ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows: list[dict] = []
    for ds_name in ("spinnerf", "lerf_mask"):
        for r in b4_rows:
            if r.get("Dataset") == ds_name and r.get("Method") in ("ours_b3", "sam2_prop", "flashsplat", "ludvig_official"):
                md_lines.append(
                    f"| {ds_name} | {r['Method']} (B4 frozen) | {r['NoC@85']} | {r['NoC@90']} | "
                    f"{r['mIoU@1']}% | {r['mIoU@3']}% | {r['mIoU@5']}% | {r['BIoU']}% | {r['P50(ms)']} |"
                )
        for m in methods:
            s = results["multiview"][ds_name]["summary"][m]
            md_lines.append(
                f"| {ds_name} | **{m}** (zero-shot) | **{s['NoC@85']:.2f}** | **{s['NoC@90']:.2f}** | "
                f"**{s['mIoU@1']:.2f}%** | **{s['mIoU@3']:.2f}%** | **{s['mIoU@5']:.2f}%** | **{s['BIoU']:.2f}%** | **{s['P50_ms']:.1f}** |"
            )
            csv_rows.append({"dataset": ds_name, "method": m, **s})

    md_lines += [
        "",
        "## 2. NVOS Scribble Benchmark (6 Held-Out Objects)",
        "",
        "| Dataset | Method | mIoU ↑ | PixelAcc ↑ | BIoU ↑ | P50 (ms) ↓ |",
        "|---|---|---:|---:|---:|---:|",
        "| nvos | ours_b3 (B4 frozen) | 89.11% | 98.50% | 25.08% | 108.6 |",
        "| nvos | sam2_prop (B4 frozen) | 81.62% | 97.12% | 21.35% | 5670.7 |",
        "| nvos | ludvig_official (B4 frozen) | 83.96% | 97.59% | 23.16% | 2064.5 |",
        "| nvos | flashsplat (B4 frozen) | 69.52% | 95.36% | 16.37% | 328.9 |",
    ]
    for m in methods:
        s = results["nvos"]["summary"][m]
        md_lines.append(
            f"| nvos | **{m}** (zero-shot) | **{s['mIoU']:.2f}%** | **{s['PixelAcc']:.2f}%** | "
            f"**{s['BIoU']:.2f}%** | **{s['P50_ms']:.1f}** |"
        )
        csv_rows.append({"dataset": "nvos", "method": m, **s})

    (out_dir / "table_f3.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    if csv_rows:
        keys = sorted({k for r in csv_rows for k in r.keys()})
        with open(out_dir / "table_f3.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)

    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
