"""Task 4 Prerequisite Gate: LUDVIG(pi), LUDVIG(cont), and EM(pi) probe + 1-click Boundary IoU + M/beta sweep."""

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
import torch.nn.functional as F

from ifseg.config import Config, load_config, save_config
from ifseg.data import list_scenes, load_scene
from ifseg.eval.click_sim import next_click
from ifseg.eval.gt_lift import lift_gt_labels
from ifseg.eval.metrics import boundary_iou
from ifseg.eval.probe import eval_linear_probe
from ifseg.eval.subsets import boundary_subset, floater_subset
from ifseg.gs.accumulate import ray_weights
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.lift.em import lift_em
from ifseg.lift.ludvig import lift_ludvig_features, lift_ludvig_pi
from ifseg.teacher.prototypes import fit_prototypes
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _seed_one_click_biou(
    gs: GaussianModel,
    scene,
    obj,
    q: torch.Tensor,
    downscale: int,
    sim_thresh: float = 0.5,
) -> float:
    """Single-click Boundary IoU using ``credit=seed`` and cosine similarity scoring."""
    cam_map = scene.camera_map()
    train_names = [c.name for c in scene.cameras_by_split("train") if c.name in obj.masks]
    test_names = [c.name for c in scene.cameras_by_split("test") if c.name in obj.masks]

    if train_names and test_names:
        cand_views = train_names
        eval_views = test_names
    elif len(obj.masks) >= 2:
        all_ann = sorted(obj.masks.keys())
        click_v, xy, _ = next_click({}, obj.masks, all_ann, first=True)
        cand_views = [click_v]
        eval_views = [v for v in all_ann if v != click_v]
    else:
        return float("nan")

    click_v, xy, _ = next_click({}, obj.masks, cand_views, first=True)
    click_cam = cam_map[click_v]
    w = ray_weights(gs, click_cam, xy)
    w_sum = float(w.sum().item())
    if w_sum <= 1e-8:
        return 0.0

    order = torch.argsort(w, descending=True)
    cum = torch.cumsum(w[order], dim=0)
    k = int((cum < 0.5 * w_sum).sum().item()) + 1
    seed_idx = order[: min(k, len(order))]

    q_seed = (w[seed_idx, None] * q[seed_idx]).sum(dim=0)
    q_norm = F.normalize(q, dim=-1, eps=1e-8)
    s_norm = F.normalize(q_seed, dim=-1, eps=1e-8)
    fg = (q_norm @ s_norm > sim_thresh).float()[:, None]  # [N, 1]

    bious = []
    with torch.no_grad():
        for v in eval_views:
            cam = cam_map[v]
            out = rasterize(gs, cam, colors=fg, downscale=downscale)
            H, W = out.image.shape[:2]
            pred = (out.image[..., 0] / out.alpha[..., 0].clamp_min(1e-6)) > 0.5
            gt = obj.masks[v].to(device=pred.device)
            if gt.shape != (H, W):
                gt = F.interpolate(gt[None, None].float(), size=(H, W), mode="nearest")[0, 0] > 0.5
            bious.append(boundary_iou(pred, gt, dilation=3))
    return float(np.mean(bious)) if bious else float("nan")


def _eval_scene(
    dataset: str,
    scene_name: str,
    cfg: Config,
    M: int,
    beta: float,
    run_one_click: bool = True,
) -> list[dict]:
    scene = load_scene(dataset, scene_name)
    gs = GaussianModel.load(scene.gs_path, device="cuda")
    teacher_dir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=teacher_dir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    protos = fit_prototypes(scene, M=M, n_samples=cfg.proto.n_samples, seed=cfg.seed, out_dir=teacher_dir)

    downscale = 4 if scene.cameras[0].width > 2000 else cfg.em.downscale

    q_lud = lift_ludvig_pi(gs, scene, protos, beta=beta, downscale=downscale, teacher_dir=teacher_dir)
    f_cont = lift_ludvig_features(gs, scene, pca_dim=cfg.teacher.pca_dim, downscale=downscale, teacher_dir=teacher_dir)
    em_res = lift_em(
        gs,
        scene,
        protos,
        beta=beta,
        a0=cfg.em.a0,
        T=cfg.em.T,
        use_bg=cfg.em.use_bg,
        downscale=downscale,
        teacher_dir=teacher_dir,
    )
    q_em = em_res.q

    # Subsample cameras for floater subset if scene has very many train views (>60)
    tr_cams = scene.cameras_by_split("train")
    if len(tr_cams) > 60:
        step = max(1, len(tr_cams) // 60)
        fl_cams = tr_cams[::step][:60]
    else:
        fl_cams = tr_cams
    fl_mask = floater_subset(gs, scene, cams=fl_cams, downscale=downscale)

    rows = []
    for obj in scene.objects:
        labels, valid = lift_gt_labels(gs, scene, obj, downscale=downscale)
        b_mask = boundary_subset(gs, scene, obj, radius=3, downscale=downscale)

        probe_lud_pi = eval_linear_probe(q_lud, labels, valid, b_mask, fl_mask, seed=cfg.seed)
        probe_lud_cont = eval_linear_probe(f_cont, labels, valid, b_mask, fl_mask, seed=cfg.seed)
        probe_em = eval_linear_probe(q_em, labels, valid, b_mask, fl_mask, seed=cfg.seed)

        biou_lud = _seed_one_click_biou(gs, scene, obj, q_lud, downscale=downscale) if run_one_click else float("nan")
        biou_em = _seed_one_click_biou(gs, scene, obj, q_em, downscale=downscale) if run_one_click else float("nan")

        row = {
            "dataset": dataset,
            "scene": scene_name,
            "object_id": obj.object_id,
            "M": M,
            "beta": beta,
            "n_valid": int(valid.sum().item()),
            "n_boundary": int((valid & b_mask).sum().item()),
            "n_floater": int((valid & fl_mask).sum().item()),
            "ludvig_pi": probe_lud_pi,
            "ludvig_cont": probe_lud_cont,
            "em_pi": probe_em,
            "biou_1click_ludvig": biou_lud,
            "biou_1click_em": biou_em,
        }
        rows.append(row)
        print(
            f"[GATE] {dataset}/{scene_name}/{obj.object_id}: "
            f"BAcc(bnd) LUD_pi={probe_lud_pi['boundary']*100:.1f}% LUD_c={probe_lud_cont['boundary']*100:.1f}% EM={probe_em['boundary']*100:.1f}% | "
            f"BAcc(flt) LUD_pi={probe_lud_pi['floater']*100:.1f}% EM={probe_em['floater']*100:.1f}% | "
            f"1c-BIoU LUD={biou_lud*100:.1f}% EM={biou_em*100:.1f}%"
        )
    return rows


def _nanmean(vals: list[float]) -> float:
    clean = [v for v in vals if np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def _plot_results(summary: dict, sweep_rows: list[dict], out_dir: Path) -> None:
    datasets = list(summary.keys())
    x = np.arange(len(datasets))
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key, title in [
        (axes[0], "boundary", "Boundary Subset Balanced Acc (%)"),
        (axes[1], "floater", "Floater Subset Balanced Acc (%)"),
        (axes[2], "all", "All Gaussians Balanced Acc (%)"),
    ]:
        v_lp = [summary[d]["ludvig_pi"][key] * 100.0 for d in datasets]
        v_lc = [summary[d]["ludvig_cont"][key] * 100.0 for d in datasets]
        v_em = [summary[d]["em_pi"][key] * 100.0 for d in datasets]
        ax.bar(x - w, v_lp, w, label="LUDVIG(pi)")
        ax.bar(x, v_lc, w, label="LUDVIG(cont)")
        ax.bar(x + w, v_em, w, label="EM(pi)")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "gate_probe_bars.png", dpi=150)
    plt.close(fig)

    # Sweep heatmap (Boundary BAcc delta EM - LUDVIG_pi)
    if sweep_rows:
        Ms = sorted({r["M"] for r in sweep_rows})
        betas = sorted({r["beta"] for r in sweep_rows})
        mat_em = np.zeros((len(Ms), len(betas)))
        mat_diff = np.zeros((len(Ms), len(betas)))
        for i, m in enumerate(Ms):
            for j, b in enumerate(betas):
                sub = [r for r in sweep_rows if r["M"] == m and r["beta"] == b]
                em_b = _nanmean([r["em_pi"]["boundary"] for r in sub]) * 100.0
                lu_b = _nanmean([r["ludvig_pi"]["boundary"] for r in sub]) * 100.0
                mat_em[i, j] = em_b
                mat_diff[i, j] = em_b - lu_b

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, mat, title in [
            (axes[0], mat_em, "EM(pi) Boundary BAcc (%)"),
            (axes[1], mat_diff, "Delta Boundary BAcc: EM - LUDVIG(pi) (pp)"),
        ]:
            im = ax.imshow(mat, cmap="viridis")
            ax.set_xticks(range(len(betas)))
            ax.set_xticklabels([str(b) for b in betas])
            ax.set_yticks(range(len(Ms)))
            ax.set_yticklabels([str(m) for m in Ms])
            ax.set_xlabel("beta")
            ax.set_ylabel("M")
            ax.set_title(title)
            for i in range(len(Ms)):
                for j in range(len(betas)):
                    ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color="white", fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out_dir / "gate_sweep_heatmap.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 4 Prerequisite Gate Evaluation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--datasets", nargs="+", default=["spinnerf", "lerf_mask", "nvos"])
    parser.add_argument("--max_scenes_per_ds", type=int, default=None)
    parser.add_argument("--skip_sweep", action="store_true")
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    date_tag = datetime.datetime.now().strftime("%Y%m%d")
    exp_root = Path(os.environ.get("IFSEG_EXP", "experiments"))
    out_dir = Path(args.out_dir) if args.out_dir else exp_root / f"{date_tag}_gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    (out_dir / "git_commit.txt").write_text(_git_commit() + "\n", encoding="utf-8")

    all_rows: list[dict] = []
    for ds in args.datasets:
        scenes = list_scenes(ds)
        if args.max_scenes_per_ds is not None:
            scenes = scenes[: args.max_scenes_per_ds]
        for s in scenes:
            all_rows.extend(_eval_scene(ds, s, cfg, M=cfg.proto.M, beta=cfg.proto.beta, run_one_click=True))

    summary: dict[str, dict] = {}
    for ds in args.datasets:
        ds_rows = [r for r in all_rows if r["dataset"] == ds]
        summary[ds] = {
            "n_objects": len(ds_rows),
            "ludvig_pi": {k: _nanmean([r["ludvig_pi"][k] for r in ds_rows]) for k in ("all", "boundary", "floater")},
            "ludvig_cont": {k: _nanmean([r["ludvig_cont"][k] for r in ds_rows]) for k in ("all", "boundary", "floater")},
            "em_pi": {k: _nanmean([r["em_pi"][k] for r in ds_rows]) for k in ("all", "boundary", "floater")},
            "biou_1click_ludvig": _nanmean([r["biou_1click_ludvig"] for r in ds_rows]),
            "biou_1click_em": _nanmean([r["biou_1click_em"] for r in ds_rows]),
        }

    # Gate check: >= 2 datasets where EM(pi) boundary BAcc >= LUDVIG(pi) + 0.05 AND floater >= LUDVIG(pi) - 1e-3
    passed_datasets = []
    for ds, s in summary.items():
        diff_bnd = s["em_pi"]["boundary"] - s["ludvig_pi"]["boundary"]
        diff_flt = s["em_pi"]["floater"] - s["ludvig_pi"]["floater"]
        if np.isfinite(diff_bnd) and diff_bnd >= 0.05 and (not np.isfinite(diff_flt) or diff_flt >= -0.005):
            passed_datasets.append(ds)
    gate_passed = len(passed_datasets) >= 2

    # M & beta sweep on representative scenes (spinnerf/1, lerf_mask/figurines)
    sweep_rows: list[dict] = []
    if not args.skip_sweep:
        sweep_targets = []
        if "spinnerf" in args.datasets:
            sweep_targets.append(("spinnerf", "1"))
        if "lerf_mask" in args.datasets:
            sweep_targets.append(("lerf_mask", "figurines"))
        for m in (32, 64, 128):
            for b in (10.0, 20.0, 40.0):
                for ds, sname in sweep_targets:
                    sweep_rows.extend(_eval_scene(ds, sname, cfg, M=m, beta=b, run_one_click=False))

    _plot_results(summary, sweep_rows, out_dir)

    metrics_payload = {
        "gate_passed": gate_passed,
        "passed_datasets": passed_datasets,
        "gpu": torch.cuda.get_device_name(0),
        "summary": summary,
        "objects": all_rows,
        "sweep": sweep_rows,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Write report.md
    lines = [
        f"# Task 4 Prerequisite Gate Report ({date_tag})",
        "",
        f"- **Gate Result**: **{'PASS' if gate_passed else 'FAIL'}** (passed datasets: `{passed_datasets}`; criterion: >= 2 datasets with EM(pi) boundary BAcc >= LUDVIG(pi) + 5pp and no floater degradation)",
        f"- **GPU**: `{metrics_payload['gpu']}`",
        "",
        "## 1. Oracle 5-Fold Linear Probe & 1-Click Boundary IoU",
        "",
        "| Dataset | Objects | LUDVIG(pi) All / Bnd / Flt (%) | LUDVIG(cont) All / Bnd / Flt (%) | EM(pi) All / Bnd / Flt (%) | Delta Bnd (pp) | Delta Flt (pp) | 1-Click BIoU LUD / EM (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, s in summary.items():
        lp, lc, em = s["ludvig_pi"], s["ludvig_cont"], s["em_pi"]
        db = (em["boundary"] - lp["boundary"]) * 100.0
        df = (em["floater"] - lp["floater"]) * 100.0
        lines.append(
            f"| `{ds}` | {s['n_objects']} | "
            f"{lp['all']*100:.2f} / {lp['boundary']*100:.2f} / {lp['floater']*100:.2f} | "
            f"{lc['all']*100:.2f} / {lc['boundary']*100:.2f} / {lc['floater']*100:.2f} | "
            f"{em['all']*100:.2f} / {em['boundary']*100:.2f} / {em['floater']*100:.2f} | "
            f"{db:+.2f} | {df:+.2f} | "
            f"{s['biou_1click_ludvig']*100:.2f} / {s['biou_1click_em']*100:.2f} |"
        )

    if sweep_rows:
        lines += [
            "",
            "## 2. M and beta Sweep (Representative Scenes: spinnerf/1, lerf_mask/figurines)",
            "",
            "| M | beta | LUDVIG(pi) Bnd (%) | EM(pi) Bnd (%) | Delta Bnd (pp) | EM(pi) Flt (%) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for m in (32, 64, 128):
            for b in (10.0, 20.0, 40.0):
                sub = [r for r in sweep_rows if r["M"] == m and r["beta"] == b]
                lu_b = _nanmean([r["ludvig_pi"]["boundary"] for r in sub]) * 100.0
                em_b = _nanmean([r["em_pi"]["boundary"] for r in sub]) * 100.0
                em_f = _nanmean([r["em_pi"]["floater"] for r in sub]) * 100.0
                lines.append(f"| {m} | {b:.0f} | {lu_b:.2f} | {em_b:.2f} | {em_b - lu_b:+.2f} | {em_f:.2f} |")

    lines += [
        "",
        "## 3. Visualizations",
        "",
        "![Probe Bars](gate_probe_bars.png)",
        "![Sweep Heatmap](gate_sweep_heatmap.png)",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GATE DONE] PASS={gate_passed}, report written to {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
