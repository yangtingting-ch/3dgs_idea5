"""Task 8 unified multi-dataset benchmark comparing Ours, LUDVIG, FlashSplat, and SAGA."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ifseg.baselines import FlashSplatBaseline, LUDVIGBaseline, SAGABaseline, train_saga_features
from ifseg.config import Config, load_config
from ifseg.data import list_scenes, load_scene
from ifseg.eval.runner import run_noc
from ifseg.gs.model import GaussianModel
from ifseg.interact.session import InteractiveSession
from ifseg.lift.ludvig import lift_ludvig_features
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _lift_cache_dir(dataset: str, scene_name: str) -> Path:
    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    base_name = "horns" if (dataset == "nvos" and scene_name.startswith("horns")) else scene_name
    d = cache_root / "lift" / dataset / base_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_or_lift_ludvig(gs: GaussianModel, scene, cfg: Config, ds: int, tdir: str) -> tuple[torch.Tensor, float]:
    p = _lift_cache_dir(scene.dataset, scene.name) / f"ludvig_cont_ds{ds}.pt"
    if p.exists():
        blob = torch.load(p, map_location="cuda", weights_only=False)
        return blob["feats"], float(blob["seconds"])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    f = lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=ds, teacher_dir=tdir)
    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    torch.save({"feats": f.cpu(), "seconds": secs}, p)
    return f, secs


def _load_or_train_saga(gs: GaussianModel, scene, ds: int) -> tuple[torch.Tensor, float]:
    p = _lift_cache_dir(scene.dataset, scene.name) / f"saga_32d_ds{ds}.pt"
    if p.exists():
        blob = torch.load(p, map_location="cuda", weights_only=False)
        return blob["feats"], float(blob["seconds"])
    f, secs = train_saga_features(gs, scene, dim=32, steps=200, downscale=ds, n_views=10)
    torch.save({"feats": f.cpu(), "seconds": secs}, p)
    return f, secs


def _summarize(records: list[dict], max_clicks: int) -> dict:
    valid = [r for r in records if not r.get("skipped", False)]
    if not valid:
        return {"n_eval": 0, "n_skipped": len(records)}

    noc85 = [r["noc"]["0.85"] for r in valid]
    noc90 = [r["noc"]["0.90"] for r in valid]
    biou = [r["final_biou"] * 100.0 for r in valid]
    setup = [r["setup_seconds"] for r in valid]
    lats = [x for r in valid for x in r["latencies_ms"]]

    miou_k = {}
    for k in (1, 3, 5):
        vals = [r["ious"][min(k - 1, len(r["ious"]) - 1)] * 100.0 for r in valid]
        miou_k[f"mIoU@{k}"] = float(np.mean(vals))

    n_fail85 = sum(1 for r in valid if r["final_iou"] < 0.85)
    return {
        "n_eval": len(valid),
        "n_skipped": len(records) - len(valid),
        "NoC@85": float(np.mean(noc85)),
        "NoC@90": float(np.mean(noc90)),
        **miou_k,
        "BIoU": float(np.mean(biou)),
        "setup_s": float(np.mean(setup)),
        "lat_p50_ms": float(np.percentile(lats, 50)) if lats else 0.0,
        "lat_p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
        "fail85_count": n_fail85,
        "fail85_rate": float(n_fail85 / len(valid)),
    }


def _write_tables(summary: dict, out_dir: Path) -> None:
    cols = ["Dataset", "Method", "n_eval", "NoC@85", "NoC@90", "mIoU@1", "mIoU@3", "mIoU@5", "BIoU", "setup_s", "P50(ms)", "P95(ms)"]
    md_lines = [
        "# Task 8 主实验结果表",
        "",
        "| " + " | ".join(cols) + " |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = [cols]
    for ds, m_dict in summary.items():
        for m_name, s in m_dict.items():
            if s.get("n_eval", 0) == 0:
                continue
            row = [
                ds,
                m_name,
                str(s["n_eval"]),
                f"{s['NoC@85']:.2f}",
                f"{s['NoC@90']:.2f}",
                f"{s['mIoU@1']:.2f}",
                f"{s['mIoU@3']:.2f}",
                f"{s['mIoU@5']:.2f}",
                f"{s['BIoU']:.2f}",
                f"{s['setup_s']:.1f}",
                f"{s['lat_p50_ms']:.1f}",
                f"{s['lat_p95_ms']:.1f}",
            ]
            md_lines.append("| " + " | ".join(row) + " |")
            csv_rows.append(row)

    (out_dir / "table_main.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with (out_dir / "table_main.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--datasets", nargs="+", default=["spinnerf", "lerf_mask", "nvos"])
    parser.add_argument("--methods", nargs="+", default=["ours", "ludvig", "flashsplat", "saga"])
    parser.add_argument("--out", default="experiments/20261216_main")
    parser.add_argument("--max-scenes", type=int, default=0, help="Limit scenes per dataset (0=all)")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: dict[str, dict[str, list[dict]]] = {}
    summary: dict[str, dict[str, dict]] = {}

    for ds_name in args.datasets:
        scenes = list_scenes(ds_name)
        if args.max_scenes > 0:
            scenes = scenes[: args.max_scenes]
        all_records[ds_name] = {m: [] for m in args.methods}

        for s_name in scenes:
            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            t_teach0 = time.perf_counter()
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            t_teach = time.perf_counter() - t_teach0
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

            f_lud, t_lud = _load_or_lift_ludvig(gs, scene, cfg, ds, tdir) if any(m in ("ours", "ludvig") for m in args.methods) else (None, 0.0)
            f_saga, t_saga = _load_or_train_saga(gs, scene, ds) if "saga" in args.methods else (None, 0.0)

            for obj in scene.objects:
                for m_name in args.methods:
                    if m_name == "ours":
                        def _make_ours(fl=f_lud, tl=t_lud, td=tdir, d=ds):
                            s = InteractiveSession(
                                gs, scene, fl, cfg=cfg.interact, mode="continuous",
                                feat_source="teacher", credit="ray", teacher_dir=td, downscale=d,
                            )
                            s.setup_seconds = lambda: float(tl)  # type: ignore[method-assign]
                            return s
                        factory = _make_ours
                    elif m_name == "ludvig":
                        factory = lambda: LUDVIGBaseline(
                            gs, scene, f_lud, setup_sec=t_lud, downscale=ds, teacher_dir=tdir,
                        )
                    elif m_name == "flashsplat":
                        factory = lambda: FlashSplatBaseline(gs, scene, downscale=ds, slackness=0.0)
                    elif m_name == "saga":
                        factory = lambda: SAGABaseline(gs, scene, f_saga, setup_sec=t_saga, downscale=ds)
                    else:
                        raise ValueError(m_name)

                    rec = run_noc(
                        factory,
                        scene,
                        obj,
                        max_clicks=cfg.eval.max_clicks,
                        iou_thresholds=cfg.eval.iou_thresholds,
                        boundary_dilation=cfg.eval.boundary_dilation,
                        k_list=cfg.eval.k_list,
                    )
                    rec["scene"] = s_name
                    rec["object"] = obj.object_id
                    all_records[ds_name][m_name].append(rec)
                    if not rec.get("skipped", False):
                        print(f"[{ds_name}/{s_name}:{obj.object_id}] {m_name:10s} NoC85={rec['noc']['0.85']:2d} IoU={rec['final_iou']*100:5.1f}% BIoU={rec['final_biou']*100:5.1f}%")

        summary[ds_name] = {m: _summarize(all_records[ds_name][m], cfg.eval.max_clicks) for m in args.methods}

    (out_dir / "metrics_main.json").write_text(
        json.dumps({"summary": summary, "records": all_records}, indent=2),
        encoding="utf-8",
    )
    _write_tables(summary, out_dir)
    print("\n" + (out_dir / "table_main.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
