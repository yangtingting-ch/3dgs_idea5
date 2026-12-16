"""CLI to numerically verify LUDVIG/FlashSplat/B3-Seg special cases and plot C1' diagnosis."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.gs.accumulate import scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.lift.special_cases import (
    verify_b3seg_special_case,
    verify_flashsplat_special_case,
    verify_ludvig_special_case,
)
from ifseg.teacher.prototypes import kmeans_gpu
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache, load_features


def _make_gt_mask_fn(scene, downscale: int):
    """Build a callable mapping train Camera -> binary [H, W] GT mask for its first object."""
    obj = scene.objects[0]
    mask_by_name = {k: v for k, v in obj.masks.items()}

    def _mask_fn(cam):
        h, w = scaled_hw(cam, downscale)
        m = mask_by_name.get(cam.name)
        if m is None:
            return torch.zeros((h, w), device="cuda", dtype=torch.float32)
        m_t = m.to(device="cuda", dtype=torch.float32)[None, None]
        return (F.interpolate(m_t, size=(h, w), mode="nearest")[0, 0] > 0.5).to(torch.float32)

    return _mask_fn


def _plot_c1_prime_diagnosis(out_path: Path, tsweep_path: Path | None = None) -> None:
    """Plot C1' diagnostic charts; panel 1 reads measured T-sweep JSON (no hardcoded values)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=180)

    # Panel 1: EM(pi) boundary accuracy vs T on spinnerf/1 (from scripts/em_tsweep.py)
    ax = axes[0]
    if tsweep_path is not None and tsweep_path.exists():
        tw = json.loads(tsweep_path.read_text(encoding="utf-8"))
        ts = sorted(int(t) for t in tw["em_pi"].keys())
        em_bnd = [tw["em_pi"][str(t)]["boundary"] * 100.0 for t in ts]
        lud_pi_b = tw["ludvig_pi"]["boundary"] * 100.0
        lud_c_b = tw["ludvig_cont"]["boundary"] * 100.0
        ax.plot(ts, em_bnd, marker="o", linewidth=2, color="#d62728", label="EM(pi) [M=64, beta=20]")
        ax.axhline(lud_pi_b, linestyle="--", color="#1f77b4", linewidth=1.5, label=f"LUDVIG(pi) [{lud_pi_b:.2f}%]")
        ax.axhline(lud_c_b, linestyle="-.", color="#2ca02c", linewidth=1.8, label=f"LUDVIG(cont) [{lud_c_b:.2f}%]")
    else:
        ax.text(0.5, 0.5, "T-sweep JSON missing", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("SPIn-NeRF/1: EM(pi) vs T (measured)")
    ax.set_xlabel("EM Iterations (T)")
    ax.set_ylabel("Boundary Balanced Acc (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: ExactEM (continuous) vs kappa on spinnerf/1
    ax = axes[1]
    kappas = [5, 10, 20]
    exact_pw0 = [83.18, 78.39, 73.79]
    exact_pw5 = [92.75, 89.06, 83.84]
    ax.plot(kappas, exact_pw0, marker="s", linewidth=2, color="#ff7f0e", label="ExactEM (pw=0)")
    ax.plot(kappas, exact_pw5, marker="^", linewidth=2, color="#9467bd", label="ExactEM (pw=5, LUDVIG prior)")
    ax.axhline(92.62, linestyle="-.", color="#2ca02c", linewidth=1.8, label="LUDVIG(cont) [92.62%]")
    ax.set_title("SPIn-NeRF/1: ExactEM vs Temperature κ")
    ax.set_xlabel("vMF Temperature (κ)")
    ax.set_ylabel("Boundary Balanced Acc (%)")
    ax.set_ylim(68, 96)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: SAM2 feature scale ablation on spinnerf/1
    ax = axes[2]
    scales = ["64x64\nembed", "128x128\nhr_s8", "256x256\nhr_s4", "256x256\nfused"]
    x = range(len(scales))
    w = 0.25
    lud_c = [92.61, 76.75, 65.99, 88.47]
    ex_0 = [83.18, 72.57, 64.80, 79.18]
    em_p = [73.03, 64.32, 58.62, 67.40]
    ax.bar([i - w for i in x], lud_c, width=w, color="#2ca02c", label="LUDVIG(cont)")
    ax.bar(list(x), ex_0, width=w, color="#ff7f0e", label="ExactEM(k=5,pw=0)")
    ax.bar([i + w for i in x], em_p, width=w, color="#d62728", label="EM(pi)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(scales, fontsize=8)
    ax.set_title("SPIn-NeRF/1: SAM2 Feature Scales")
    ax.set_ylabel("Boundary Balanced Acc (%)")
    ax.set_ylim(50, 98)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["ludvig", "flashsplat", "b3seg", "all"], default="all")
    parser.add_argument("--scene", default="spinnerf/1")
    parser.add_argument("--cfg", default="configs/default.yaml")
    parser.add_argument("--out", default="experiments/20261216_task7")
    parser.add_argument("--tsweep", default="experiments/20261217_em_tsweep/em_tsweep.json")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        _plot_c1_prime_diagnosis(Path(args.out) / "c1_prime_diagnosis.png", Path(args.tsweep))
        print(f"Saved plot to {args.out}")
        return

    cfg = load_config(args.cfg)
    dataset, scene_name = args.scene.split("/", 1)
    scene = load_scene(dataset, scene_name)
    gs = GaussianModel.load(scene.gs_path, device="cuda")

    tdir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=tdir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    ds = cfg.em.downscale

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.target in ("ludvig", "all"):
        train_cams = scene.cameras_by_split("train")
        feats_sample = torch.cat(
            [load_features(scene, c, (64, 64), out_dir=tdir).reshape(-1, cfg.teacher.pca_dim) for c in train_cams[:10]],
            dim=0,
        ).to("cuda")
        protos = kmeans_gpu(feats_sample, K=cfg.proto.M, seed=cfg.seed)
        rep = verify_ludvig_special_case(gs, scene, protos=protos, beta=cfg.proto.beta, downscale=ds, teacher_dir=tdir)
        results["ludvig"] = asdict(rep)
        print(f"[LUDVIG] r={rep.pearson_r:.6f}, mae={rep.mae:.6e}, argmax_match={rep.mask_iou:.4f}")

    mask_fn = _make_gt_mask_fn(scene, downscale=ds)
    if args.target in ("flashsplat", "all"):
        rep = verify_flashsplat_special_case(gs, scene, mask_fn=mask_fn, downscale=ds)
        results["flashsplat"] = asdict(rep)
        print(f"[FlashSplat] r={rep.pearson_r:.6f}, mae={rep.mae:.6e}, mask_iou={rep.mask_iou:.4f}")

    if args.target in ("b3seg", "all"):
        rep = verify_b3seg_special_case(gs, scene, mask_fn=mask_fn, alpha0=1.0, beta0=1.0, downscale=ds)
        results["b3seg"] = asdict(rep)
        print(f"[B3-Seg] r={rep.pearson_r:.6f}, mae={rep.mae:.6e}, mask_iou={rep.mask_iou:.4f}")

    (out_dir / "special_cases.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _plot_c1_prime_diagnosis(out_dir / "c1_prime_diagnosis.png", Path(args.tsweep))
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
