"""Task 8 plotting script: NoC curves, ablation charts, and qualitative removal comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ifseg.baselines import FlashSplatBaseline
from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.eval.click_sim import next_click
from ifseg.eval.runner import _resize_mask
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.interact.session import InteractiveSession
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def plot_noc_curves(metrics_path: Path, out_path: Path) -> None:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    records = data["records"]
    datasets = [
        ds for ds in records.keys()
        if any(not r.get("skipped", False) for recs in records[ds].values() for r in recs)
    ]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.2), dpi=180)
    if len(datasets) == 1:
        axes = [axes]

    colors = {"ours": "#2ca02c", "ludvig": "#1f77b4", "flashsplat": "#ff7f0e", "saga": "#9467bd"}
    labels = {"ours": "Ours (LUDVIG+ray)", "ludvig": "LUDVIG", "flashsplat": "FlashSplat", "saga": "SAGA"}

    for ax, ds in zip(axes, datasets):
        for m, recs in records[ds].items():
            valid = [r for r in recs if not r.get("skipped", False)]
            if not valid:
                continue
            max_k = max(len(r["ious"]) for r in valid)
            xs = list(range(1, max_k + 1))
            ys = [
                np.mean([r["ious"][min(k - 1, len(r["ious"]) - 1)] * 100.0 for r in valid])
                for k in xs
            ]
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=2, color=colors.get(m, None), label=labels.get(m, m))
        ax.set_title(f"{ds} (n={len([r for r in next(iter(records[ds].values())) if not r.get('skipped', False)])})")
        ax.set_xlabel("Click #")
        ax.set_ylabel("mIoU (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ablation_charts(ablation_path: Path, out_path: Path) -> None:
    data = json.loads(ablation_path.read_text(encoding="utf-8"))
    summary = data["summary"]
    datasets = list(summary.keys())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    # Panel 1: kappa sweep on mIoU@5
    ax = axes[0]
    k_names = ["kappa_0", "kappa_2", "ours_default (ray, k=5, teacher, topk)", "kappa_10", "kappa_20"]
    k_vals = [0, 2, 5, 10, 20]
    for ds in datasets:
        ys = [summary[ds][kn]["mIoU@5"] for kn in k_names if kn in summary[ds]]
        if len(ys) == len(k_vals):
            ax.plot(k_vals, ys, marker="o", linewidth=2, label=ds)
    ax.set_title("Ray Attribution Temperature κ (mIoU@5)")
    ax.set_xlabel("κ")
    ax.set_ylabel("mIoU@5 (%)")
    ax.grid(alpha=0.3)
    ax.legend()

    # Panel 2: representation & credit comparison (mIoU@5)
    ax = axes[1]
    comp_keys = [
        ("ours_default (ray, k=5, teacher, topk)", "Ours (cont+ray)"),
        ("credit_seed", "cont+seed"),
        ("repr_exact_em_pw5", "ExactEM+ray"),
        ("repr_ludvig_pi", "LUDVIG(pi)+ray"),
        ("repr_em_pi", "EM(pi)+ray"),
    ]
    x = np.arange(len(comp_keys))
    w = 0.35
    for idx, ds in enumerate(datasets[:2]):
        vals = [summary[ds][k]["mIoU@5"] for k, _ in comp_keys]
        ax.bar(x + (idx - 0.5) * w, vals, width=w, label=ds)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in comp_keys], rotation=20, ha="right", fontsize=8)
    ax.set_title("Representation & Credit Ablation (mIoU@5)")
    ax.set_ylabel("mIoU@5 (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_qualitative_removal(out_path: Path, cfg_path: str = "configs/default.yaml") -> None:
    cfg = load_config(cfg_path)
    scene = load_scene("spinnerf", "1")
    gs = GaussianModel.load(scene.gs_path, device="cuda")
    tdir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    ds = cfg.em.downscale

    import os
    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache"))
    feats = torch.load(cache_root / "lift" / "spinnerf" / "1" / f"ludvig_cont_ds{ds}.pt", map_location="cuda", weights_only=False)["feats"]

    obj = scene.objects[0]
    train_cams = [c.name for c in scene.cameras_by_split("train") if c.name in obj.masks]
    test_cam = [c for c in scene.cameras_by_split("test") if c.name in obj.masks][0]
    cam_map = scene.camera_map()

    def _run_3_clicks(credit: str):
        sess = InteractiveSession(gs, scene, feats, cfg=cfg.interact, credit=credit, teacher_dir=tdir, downscale=ds)
        pred_c = {}
        for i in range(3):
            vn, xy, pos = next_click(pred_c, {v: obj.masks[v] for v in train_cams}, train_cams, first=(i == 0))
            sess.add_click(cam_map[vn], xy, pos)
            for v in train_cams[:10]:
                c = cam_map[v]
                pred_c[v] = _resize_mask(sess.render_mask(c), (c.height, c.width), sess.gs.device)
        rgb_full = rasterize(gs, test_cam, downscale=ds).image.clamp(0, 1).cpu().numpy()
        mask = sess.render_mask(test_cam, downscale=ds).cpu().numpy()
        keep = ~sess.selection()
        rgb_del = rasterize(gs.subset(keep), test_cam, downscale=ds).image.clamp(0, 1).cpu().numpy()
        return rgb_full, mask, rgb_del

    rgb_full, mask_ray, del_ray = _run_3_clicks("ray")
    _, mask_seed, del_seed = _run_3_clicks("seed")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=180)
    tint = np.array([0.1, 0.95, 0.25], dtype=np.float32)

    ov_ray = rgb_full.copy()
    ov_ray[mask_ray] = 0.55 * ov_ray[mask_ray] + 0.45 * tint
    ov_seed = rgb_full.copy()
    ov_seed[mask_seed] = 0.55 * ov_seed[mask_seed] + 0.45 * tint

    axes[0, 0].imshow(ov_ray); axes[0, 0].set_title("Ours (credit=ray) 3-click Mask"); axes[0, 0].axis("off")
    axes[0, 1].imshow(ov_seed); axes[0, 1].set_title("Ablation (credit=seed) 3-click Mask"); axes[0, 1].axis("off")
    axes[1, 0].imshow(del_ray); axes[1, 0].set_title("Ours (credit=ray) Object Removal"); axes[1, 0].axis("off")
    axes[1, 1].imshow(del_seed); axes[1, 1].set_title("Ablation (credit=seed) Object Removal"); axes[1, 1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="experiments/20261216_main")
    args = parser.parse_args()

    out_dir = Path(args.dir)
    fig_dir = out_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "metrics_main.json").exists():
        plot_noc_curves(out_dir / "metrics_main.json", fig_dir / "noc_curves_main.png")
    if (out_dir / "metrics_ablation.json").exists():
        plot_ablation_charts(out_dir / "metrics_ablation.json", fig_dir / "ablation_kappa_credit.png")
    plot_qualitative_removal(fig_dir / "qualitative_clicks_and_removal.png")
    print(f"Saved Task 8 figures to {fig_dir}")


if __name__ == "__main__":
    main()
