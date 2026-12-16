"""Task 8 ablation study script: click attribution & Gaussian representation ablations."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ifseg.config import Config, load_config
from ifseg.data import list_scenes, load_scene
from ifseg.eval.runner import run_noc
from ifseg.gs.model import GaussianModel
from ifseg.interact.session import InteractiveSession
from ifseg.lift.em import lift_em
from ifseg.lift.exact_em import lift_exact_em
from ifseg.lift.ludvig import lift_ludvig_features, lift_ludvig_pi
from ifseg.teacher.prototypes import fit_prototypes
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _lift_cache_dir(dataset: str, scene_name: str) -> Path:
    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    base_name = "horns" if (dataset == "nvos" and scene_name.startswith("horns")) else scene_name
    d = cache_root / "lift" / dataset / base_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_or_lift_all(gs: GaussianModel, scene, cfg: Config, ds: int, tdir: str) -> dict:
    ldir = _lift_cache_dir(scene.dataset, scene.name)
    out = {}

    p_cont = ldir / f"ludvig_cont_ds{ds}.pt"
    if p_cont.exists():
        b = torch.load(p_cont, map_location="cuda", weights_only=False)
        out["ludvig_cont"] = (b["feats"], float(b["seconds"]), "continuous", None)
    else:
        t0 = time.perf_counter()
        f = lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=ds, teacher_dir=tdir)
        secs = time.perf_counter() - t0
        torch.save({"feats": f.cpu(), "seconds": secs}, p_cont)
        out["ludvig_cont"] = (f, secs, "continuous", None)

    protos = fit_prototypes(scene, M=cfg.proto.M, n_samples=cfg.proto.n_samples, seed=cfg.seed, out_dir=tdir)

    p_lud_pi = ldir / f"ludvig_pi_M{cfg.proto.M}_b{int(cfg.proto.beta)}_ds{ds}.pt"
    if p_lud_pi.exists():
        b = torch.load(p_lud_pi, map_location="cuda", weights_only=False)
        out["ludvig_pi"] = (b["q"], float(b["seconds"]), "discrete", protos)
    else:
        t0 = time.perf_counter()
        q = lift_ludvig_pi(gs, scene, protos=protos, beta=cfg.proto.beta, downscale=ds, teacher_dir=tdir)
        secs = time.perf_counter() - t0
        torch.save({"q": q.cpu(), "seconds": secs}, p_lud_pi)
        out["ludvig_pi"] = (q, secs, "discrete", protos)

    p_em_pi = ldir / f"em_pi_M{cfg.proto.M}_b{int(cfg.proto.beta)}_ds{ds}.pt"
    if p_em_pi.exists():
        b = torch.load(p_em_pi, map_location="cuda", weights_only=False)
        out["em_pi"] = (b["q"], float(b["seconds"]), "discrete", protos)
    else:
        res = lift_em(gs, scene, protos, beta=cfg.proto.beta, a0=cfg.em.a0, T=cfg.em.T, use_bg=cfg.em.use_bg, downscale=ds, teacher_dir=tdir)
        torch.save({"q": res.q.cpu(), "seconds": res.seconds}, p_em_pi)
        out["em_pi"] = (res.q, res.seconds, "discrete", protos)

    p_ex = ldir / f"exact_em_k{int(cfg.exact_em.kappa)}_pw{int(cfg.exact_em.prior_weight)}_ds{ds}.pt"
    if p_ex.exists():
        b = torch.load(p_ex, map_location="cuda", weights_only=False)
        out["exact_em"] = (b["f"], float(b["seconds"]), "continuous", None)
    else:
        f_init = out["ludvig_cont"][0]
        res = lift_exact_em(
            gs, scene, kappa=cfg.exact_em.kappa, T=cfg.exact_em.T, K=cfg.exact_em.K,
            use_bg=cfg.exact_em.use_bg, downscale=ds, prior_weight=cfg.exact_em.prior_weight,
            init_f=f_init, prior_f=f_init, teacher_dir=tdir,
        )
        torch.save({"f": res.f.cpu(), "seconds": res.seconds}, p_ex)
        out["exact_em"] = (res.f, res.seconds, "continuous", None)

    return out


def _summarize(records: list[dict]) -> dict:
    valid = [r for r in records if not r.get("skipped", False)]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--datasets", nargs="+", default=["spinnerf", "lerf_mask"])
    parser.add_argument("--out", default="experiments/20261216_main")
    args = parser.parse_args()

    cfg = load_config(args.cfg)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # (name, repr_key, interact_overrides)
    ablations = [
        ("ours_default (ray, k=5, teacher, topk)", "ludvig_cont", {}),
        ("credit_seed", "ludvig_cont", {"credit": "seed"}),
        ("kappa_0", "ludvig_cont", {"kappa": 0.0}),
        ("kappa_2", "ludvig_cont", {"kappa": 2.0}),
        ("kappa_10", "ludvig_cont", {"kappa": 10.0}),
        ("kappa_20", "ludvig_cont", {"kappa": 20.0}),
        ("feat_rendered", "ludvig_cont", {"feat_source": "rendered"}),
        ("weight_exact_ray", "ludvig_cont", {"use_topk_ray": False}),
        ("rho_0.01", "ludvig_cont", {"rho": 0.01}),
        ("rho_0.20", "ludvig_cont", {"rho": 0.20}),
        ("lam_0.001", "ludvig_cont", {"lam": 0.001}),
        ("lam_0.10", "ludvig_cont", {"lam": 0.10}),
        ("repr_exact_em_pw5", "exact_em", {}),
        ("repr_ludvig_pi", "ludvig_pi", {}),
        ("repr_em_pi", "em_pi", {}),
    ]

    records = {ds: {name: [] for name, _, _ in ablations} for ds in args.datasets}

    for ds_name in args.datasets:
        for s_name in list_scenes(ds_name):
            scene = load_scene(ds_name, s_name)
            gs = GaussianModel.load(scene.gs_path, device="cuda")
            tdir = str(default_teacher_dir(scene.dataset, scene.name))
            extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
            ds = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale
            reprs = _load_or_lift_all(gs, scene, cfg, ds, tdir)

            for obj in scene.objects:
                for ab_name, rkey, ov in ablations:
                    feats, secs, mode, protos = reprs[rkey]
                    icfg = replace(cfg.interact, **ov)

                    def _factory(f=feats, sc=secs, md=mode, pr=protos, ic=icfg, td=tdir, d=ds):
                        s = InteractiveSession(
                            gs, scene, f, cfg=ic, mode=md, protos=pr,
                            feat_source=ic.feat_source, credit=ic.credit,
                            teacher_dir=td, downscale=d,
                        )
                        s.setup_seconds = lambda: float(sc)  # type: ignore[method-assign]
                        return s

                    rec = run_noc(
                        _factory, scene, obj,
                        max_clicks=cfg.eval.max_clicks,
                        iou_thresholds=cfg.eval.iou_thresholds,
                        boundary_dilation=cfg.eval.boundary_dilation,
                        k_list=cfg.eval.k_list,
                    )
                    rec["scene"] = s_name
                    rec["object"] = obj.object_id
                    records[ds_name][ab_name].append(rec)

    summary = {ds: {name: _summarize(records[ds][name]) for name, _, _ in ablations} for ds in args.datasets}
    (out_dir / "metrics_ablation.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")

    cols = ["Dataset", "Ablation", "n_eval", "NoC@85", "NoC@90", "mIoU@1", "mIoU@3", "mIoU@5", "BIoU", "P50(ms)"]
    md = ["# Task 8 消融实验结果表", "", "| " + " | ".join(cols) + " |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    csv_rows = [cols]
    for ds_name in args.datasets:
        for ab_name, _, _ in ablations:
            s = summary[ds_name][ab_name]
            if s.get("n_eval", 0) == 0:
                continue
            row = [
                ds_name, ab_name, str(s["n_eval"]),
                f"{s['NoC@85']:.2f}", f"{s['NoC@90']:.2f}",
                f"{s['mIoU@1']:.2f}", f"{s['mIoU@3']:.2f}", f"{s['mIoU@5']:.2f}",
                f"{s['BIoU']:.2f}", f"{s['P50_ms']:.1f}",
            ]
            md.append("| " + " | ".join(row) + " |")
            csv_rows.append(row)

    (out_dir / "table_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (out_dir / "table_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)
    print("\n" + (out_dir / "table_ablation.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
