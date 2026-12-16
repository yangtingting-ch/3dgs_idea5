"""Task 5 multi-view NoC evaluation and credit-assignment comparison script."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ifseg.config import Config, load_config, save_config
from ifseg.data import list_scenes, load_scene
from ifseg.eval.runner import run_noc
from ifseg.gs.model import GaussianModel
from ifseg.interact.session import InteractiveSession
from ifseg.lift.em import lift_em
from ifseg.lift.exact_em import lift_exact_em
from ifseg.lift.ludvig import lift_ludvig_features
from ifseg.teacher.prototypes import fit_prototypes
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _lift_cache_dir(dataset: str, scene_name: str) -> Path:
    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    base_name = "horns" if (dataset == "nvos" and scene_name.startswith("horns")) else scene_name
    d = cache_root / "lift" / dataset / base_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_or_compute_reprs(
    gs: GaussianModel,
    scene,
    cfg: Config,
    downscale: int,
    teacher_dir: str,
    methods: list[str],
) -> dict[str, dict]:
    """Compute or load cached lifted representations needed by ``methods``."""
    ldir = _lift_cache_dir(scene.dataset, scene.name)
    out: dict[str, dict] = {}

    need_cont = any(m in ("ludvig_cont_ray", "ludvig_cont_seed", "exact_em_ray") for m in methods)
    need_em_pi = "em_pi_ray" in methods
    need_exact = "exact_em_ray" in methods

    if need_cont:
        p = ldir / f"ludvig_cont_ds{downscale}.pt"
        if p.exists():
            blob = torch.load(p, map_location="cuda", weights_only=False)
            f_lud, t_lud = blob["feats"], float(blob["seconds"])
        else:
            import time
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            f_lud = lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=downscale, teacher_dir=teacher_dir)
            torch.cuda.synchronize()
            t_lud = time.perf_counter() - t0
            torch.save({"feats": f_lud.cpu(), "seconds": t_lud}, p)
        out["ludvig_cont"] = {"feats": f_lud, "seconds": t_lud, "mode": "continuous", "protos": None}

    if need_em_pi:
        protos = fit_prototypes(scene, M=cfg.proto.M, n_samples=cfg.proto.n_samples, seed=cfg.seed, out_dir=teacher_dir)
        p = ldir / f"em_pi_M{cfg.proto.M}_b{int(cfg.proto.beta)}_ds{downscale}.pt"
        if p.exists():
            blob = torch.load(p, map_location="cuda", weights_only=False)
            q_em, t_em = blob["q"], float(blob["seconds"])
        else:
            res = lift_em(gs, scene, protos, beta=cfg.proto.beta, a0=cfg.em.a0, T=cfg.em.T, use_bg=cfg.em.use_bg, downscale=downscale, teacher_dir=teacher_dir)
            q_em, t_em = res.q, res.seconds
            torch.save({"q": q_em.cpu(), "seconds": t_em}, p)
        out["em_pi"] = {"feats": q_em, "seconds": t_em, "mode": "discrete", "protos": protos}

    if need_exact:
        f_init = out["ludvig_cont"]["feats"]
        p = ldir / f"exact_em_k{int(cfg.exact_em.kappa)}_pw{int(cfg.exact_em.prior_weight)}_ds{downscale}.pt"
        if p.exists():
            blob = torch.load(p, map_location="cuda", weights_only=False)
            f_ex, t_ex = blob["f"], float(blob["seconds"])
        else:
            res = lift_exact_em(
                gs, scene,
                kappa=cfg.exact_em.kappa,
                T=cfg.exact_em.T,
                K=cfg.exact_em.K,
                use_bg=cfg.exact_em.use_bg,
                prior_weight=cfg.exact_em.prior_weight,
                downscale=downscale,
                init_f=f_init,
                teacher_dir=teacher_dir,
            )
            f_ex, t_ex = res.f, res.seconds
            torch.save({"f": f_ex.cpu(), "seconds": t_ex}, p)
        out["exact_em"] = {"feats": f_ex, "seconds": t_ex, "mode": "continuous", "protos": None}

    return out


METHOD_SPECS = {
    "ludvig_cont_ray": ("ludvig_cont", "ray", "LUDVIG(cont) + ray"),
    "ludvig_cont_seed": ("ludvig_cont", "seed", "LUDVIG(cont) + seed"),
    "em_pi_ray": ("em_pi", "ray", "EM(pi) + ray"),
    "exact_em_ray": ("exact_em", "ray", "ExactEM(k=5,pw=5) + ray"),
}


def _plot_noc_curves(rows: list[dict], methods: list[str], out_dir: Path, max_clicks: int) -> None:
    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), squeeze=False)
    xs = np.arange(1, max_clicks + 1)

    for ax, ds in zip(axes[0], datasets):
        for m in methods:
            sub = [r for r in rows if r["dataset"] == ds and r["method"] == m and not r.get("skipped")]
            if not sub:
                continue
            mat = np.zeros((len(sub), max_clicks), dtype=float)
            for idx, r in enumerate(sub):
                ious = r["ious"]
                for k in range(max_clicks):
                    mat[idx, k] = ious[min(k, len(ious) - 1)] * 100.0
            ax.plot(xs, mat.mean(axis=0), marker="o", markersize=3, label=METHOD_SPECS[m][2])
        ax.set_title(f"{ds} Multi-View IoU vs Clicks")
        ax.set_xlabel("Clicks")
        ax.set_ylabel("Mean Test IoU (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "noc_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate InteractiveSession on multi-view NoC benchmarks.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--method", type=str, default="all", help="'ours', 'all', or comma-separated method keys")
    parser.add_argument("--datasets", nargs="+", default=["spinnerf", "lerf_mask"])
    parser.add_argument("--max_scenes_per_ds", type=int, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.method == "ours":
        methods = ["ludvig_cont_ray"]
    elif args.method == "all":
        methods = ["ludvig_cont_ray", "ludvig_cont_seed", "em_pi_ray", "exact_em_ray"]
    else:
        methods = [m.strip() for m in args.method.split(",") if m.strip()]

    date_tag = datetime.datetime.now().strftime("%Y%m%d")
    exp_root = Path(os.environ.get("IFSEG_EXP", "experiments"))
    out_dir = Path(args.out_dir) if args.out_dir else exp_root / f"{date_tag}_task5_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    (out_dir / "git_commit.txt").write_text(_git_commit() + "\n", encoding="utf-8")

    rows: list[dict] = []
    for ds in args.datasets:
        scenes = list_scenes(ds)
        if args.max_scenes_per_ds is not None:
            scenes = scenes[: args.max_scenes_per_ds]
        for sname in scenes:
            scene = load_scene(ds, sname)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            downscale = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
            reprs = _load_or_compute_reprs(gs, scene, cfg, downscale=downscale, teacher_dir=tdir, methods=methods)

            for obj in scene.objects:
                for mkey in methods:
                    rname, credit, _ = METHOD_SPECS[mkey]
                    rinfo = reprs[rname]

                    def _factory(r=rinfo, cr=credit, td=tdir, ds_val=downscale):
                        return InteractiveSession(
                            gs=gs,
                            scene=scene,
                            feats=r["feats"],
                            cfg=cfg.interact,
                            mode=r["mode"],
                            protos=r["protos"],
                            beta=cfg.proto.beta,
                            feat_source=cfg.interact.feat_source,
                            credit=cr,
                            teacher_dir=td,
                            downscale=ds_val,
                            setup_time=r["seconds"],
                        )

                    res = run_noc(
                        _factory,
                        scene=scene,
                        obj=obj,
                        max_clicks=cfg.eval.max_clicks,
                        iou_thresholds=cfg.eval.iou_thresholds,
                        boundary_dilation=cfg.eval.boundary_dilation,
                        k_list=cfg.eval.k_list,
                    )
                    res.update({"dataset": ds, "scene": sname, "object_id": obj.object_id, "method": mkey})
                    rows.append(res)
                    if not res.get("skipped"):
                        print(
                            f"[EVAL] {ds}/{sname}/{obj.object_id} | {mkey:17s} | "
                            f"NoC85={res['noc']['0.85']:2d} NoC90={res['noc']['0.90']:2d} | "
                            f"IoU@1={float(res['miou_at_k']['1'])*100:5.1f}% IoU@5={float(res['miou_at_k']['5'])*100:5.1f}% "
                            f"BIoU={res['final_biou']*100:5.1f}%"
                        )

    # Aggregate summary
    summary: dict[str, dict] = {}
    for ds in args.datasets:
        summary[ds] = {}
        for m in methods:
            sub = [r for r in rows if r["dataset"] == ds and r["method"] == m and not r.get("skipped")]
            if not sub:
                continue
            lats = [x for r in sub for x in r["latencies_ms"]]
            summary[ds][m] = {
                "n_objects": len(sub),
                "noc_85": float(np.mean([r["noc"]["0.85"] for r in sub])),
                "noc_90": float(np.mean([r["noc"]["0.90"] for r in sub])),
                "miou_1": float(np.mean([float(r["miou_at_k"]["1"]) for r in sub])),
                "miou_3": float(np.mean([float(r["miou_at_k"]["3"]) for r in sub])),
                "miou_5": float(np.mean([float(r["miou_at_k"]["5"]) for r in sub])),
                "final_biou": float(np.mean([r["final_biou"] for r in sub])),
                "setup_seconds": float(np.mean([r["setup_seconds"] for r in sub])),
                "latency_p50_ms": float(np.percentile(lats, 50)) if lats else 0.0,
                "latency_p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
            }

    _plot_noc_curves(rows, methods, out_dir, cfg.eval.max_clicks)
    payload = {"gpu": torch.cuda.get_device_name(0), "summary": summary, "objects": rows}
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        f"# Task 5 Interactive Segmentation Evaluation ({date_tag})",
        "",
        f"- **GPU**: `{payload['gpu']}`",
        "",
        "| Dataset | Method | Objects | NoC@85 | NoC@90 | mIoU@1 (%) | mIoU@3 (%) | mIoU@5 (%) | Final BIoU (%) | Setup (s) | Click P50/P95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in args.datasets:
        for m in methods:
            if m not in summary.get(ds, {}):
                continue
            s = summary[ds][m]
            lines.append(
                f"| `{ds}` | {METHOD_SPECS[m][2]} | {s['n_objects']} | "
                f"{s['noc_85']:.2f} | {s['noc_90']:.2f} | "
                f"{s['miou_1']*100:.2f} | {s['miou_3']*100:.2f} | {s['miou_5']*100:.2f} | "
                f"{s['final_biou']*100:.2f} | {s['setup_seconds']:.2f} | "
                f"{s['latency_p50_ms']:.1f} / {s['latency_p95_ms']:.1f} |"
            )
    lines += ["", "![NoC Curves](noc_curves.png)"]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[EVAL DONE] report written to {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
