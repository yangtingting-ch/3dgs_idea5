"""Plan B B5: generate final Markdown/LaTeX paper tables and figures directly from frozen B4 JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_LABELS = {
    "ours_b3": ("\\textbf{Ours (DenseRay+MAP)}", "**Ours (DenseRay+MAP)**"),
    "ablation_k0": ("Ablation ($\\kappa=0$)", "Ablation (`k=0`)"),
    "ablation_noprior": ("Ablation (No Prior)", "Ablation (`noprior`)"),
    "ours_v2": ("Ours v2 (Sparse Ray)", "Ours v2 (Sparse Ray)"),
    "flashsplat": ("FlashSplat", "FlashSplat"),
    "ludvig_official": ("LUDVIG (GraphDiff)", "LUDVIG (GraphDiff)"),
    "sam2_prop": ("SAM2Prop (Video)", "SAM2Prop (Video)"),
}


def _plot_noc_curves(metrics: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    styles = {
        "ours_b3": ("#2ca02c", "-", 2.4, "Ours (DenseRay+MAP)"),
        "ablation_noprior": ("#8c564b", "--", 1.5, "Ablation (No Prior)"),
        "ours_v2": ("#17becf", ":", 1.6, "Ours v2 (Sparse Ray)"),
        "flashsplat": ("#ff7f0e", "-.", 1.7, "FlashSplat"),
        "ludvig_official": ("#1f77b4", "--", 1.5, "LUDVIG (GraphDiff)"),
        "sam2_prop": ("#9467bd", "-", 1.9, "SAM2Prop (Video)"),
    }
    titles = {
        "spinnerf": "SPIn-NeRF Test (n=7)",
        "lerf_mask": "LERF-Mask Test (n=13)",
    }
    for ax, ds in zip(axes, ("spinnerf", "lerf_mask")):
        recs_by_m = metrics["multiview"][ds]["records"]
        for m, (color, ls, lw, lbl) in styles.items():
            recs = [r for r in recs_by_m.get(m, []) if not r.get("skipped", False)]
            if not recs:
                continue
            max_k = 20
            xs = list(range(1, max_k + 1))
            ys = [
                float(np.mean([r["ious"][min(k - 1, len(r["ious"]) - 1)] * 100.0 for r in recs]))
                for k in xs
            ]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, label=lbl)
        ax.set_title(titles[ds])
        ax.set_xlabel("Click #")
        ax.set_ylabel("mIoU (%)")
        ax.set_xlim(1, 20)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_latency_breakdown(latency: dict, out_path: Path) -> None:
    keys = [
        ("sam2_cached_view_ms", "SAM2\n(cached)"),
        ("sam2_new_view_ms", "SAM2\n(new view)"),
        ("ray_attribution_ms", "Top-K Ray\nAttrib."),
        ("map_solve_ms", "3D MAP\nSolve"),
        ("render_mask_ms", "Mask\nRender"),
    ]
    labels = [lbl for _, lbl in keys]
    p50 = [latency[k]["p50"] for k, _ in keys]
    p95 = [latency[k]["p95"] for k, _ in keys]
    x = np.arange(len(keys))
    w = 0.36

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=180)
    b1 = ax.bar(x - w / 2, p50, width=w, color="#2ca02c", label="P50 (ms)")
    b2 = ax.bar(x + w / 2, p95, width=w, color="#ff7f0e", label="P95 (ms)")
    ax.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"100-Click Latency Breakdown ({latency['scene']}, {latency['gpu']})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_ablation_bars(metrics: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=180)
    comp = [
        ("ours_b3", "Ours\n(k=10)"),
        ("ablation_k0", "No Feat.\n(k=0)"),
        ("ablation_noprior", "No Prior"),
        ("ours_v2", "Ours v2\n(Sparse)"),
        ("flashsplat", "FlashSplat"),
    ]
    colors = ["#2ca02c", "#74c476", "#8c564b", "#17becf", "#ff7f0e"]
    x = np.arange(len(comp))

    panels = [
        (axes[0], "SPIn-NeRF test mIoU@5 (%)", [metrics["multiview"]["spinnerf"]["summary"]["mIoU@5"][m]["mean"] for m, _ in comp]),
        (axes[1], "LERF-Mask test mIoU@1 (%)", [metrics["multiview"]["lerf_mask"]["summary"]["mIoU@1"][m]["mean"] for m, _ in comp]),
        (axes[2], "NVOS test mIoU (%)", [metrics["nvos"]["summary"]["mIoU"][m]["mean"] for m, _ in comp]),
    ]
    for ax, title, vals in panels:
        bars = ax.bar(x, vals, color=colors)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in comp], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b4-dir", default="experiments/20261220_b4_test")
    parser.add_argument("--task7-dir", default="experiments/20261216_task7")
    parser.add_argument("--tsweep", default="experiments/20261217_em_tsweep/em_tsweep.json")
    parser.add_argument("--out", default="experiments/20261220_b5_paper")
    args = parser.parse_args()

    b4 = Path(args.b4_dir)
    out = Path(args.out)
    fig_dir = out / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((b4 / "metrics.json").read_text(encoding="utf-8"))
    latency = json.loads((b4 / "latency.json").read_text(encoding="utf-8"))
    fail = json.loads((b4 / "failure_stats.json").read_text(encoding="utf-8"))
    t7 = json.loads((Path(args.task7_dir) / "special_cases.json").read_text(encoding="utf-8")) if (Path(args.task7_dir) / "special_cases.json").exists() else None
    tw = json.loads(Path(args.tsweep).read_text(encoding="utf-8")) if Path(args.tsweep).exists() else None

    sp = metrics["multiview"]["spinnerf"]["summary"]
    lm = metrics["multiview"]["lerf_mask"]["summary"]
    nv = metrics["nvos"]["summary"]
    order = ["ours_b3", "ablation_k0", "ablation_noprior", "ours_v2", "flashsplat", "ludvig_official", "sam2_prop"]

    # 1. Markdown summary (100% from frozen JSON)
    md = [
        "# IFSeg 论文终稿汇总（Plan B B5，全部数值由冻结 JSON 自动生成）",
        "",
        "## 表 1：封闭 `test` 集主实验结果（共 26 个未调参对象）",
        "",
        "| 方法 | SPIn NoC@85 ↓ | SPIn mIoU@1 ↑ | SPIn mIoU@5 ↑ | SPIn BIoU ↑ | LERF NoC@85 ↓ | LERF mIoU@1 ↑ | LERF mIoU@5 ↑ | LERF BIoU ↑ | NVOS mIoU ↑ | NVOS Acc ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in order:
        _, mlbl = METHOD_LABELS[m]
        md.append(
            f"| {mlbl} | {sp['NoC@85'][m]['mean']:.2f} | {sp['mIoU@1'][m]['mean']:.2f}% | "
            f"{sp['mIoU@5'][m]['mean']:.2f}% | {sp['BIoU'][m]['mean']:.2f}% | "
            f"{lm['NoC@85'][m]['mean']:.2f} | {lm['mIoU@1'][m]['mean']:.2f}% | "
            f"{lm['mIoU@5'][m]['mean']:.2f}% | {lm['BIoU'][m]['mean']:.2f}% | "
            f"{nv['mIoU'][m]['mean']:.2f}% | {nv['PixelAcc'][m]['mean']:.2f}% |"
        )

    md += [
        "",
        "## 表 2：配对 Wilcoxon 显著性检验（`ours_b3` vs 关键消融/基线）",
        "",
        "| 数据集 | 指标 | vs `noprior` Δ (p) | vs `ours_v2` Δ (p) | vs `flashsplat` Δ (p) | vs `sam2_prop` Δ (p) | vs `k=0` Δ (p) |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds_name, s, mlist in [
        ("SPIn-NeRF", sp, ("NoC@85", "mIoU@1", "mIoU@5", "BIoU")),
        ("LERF-Mask", lm, ("NoC@85", "mIoU@1", "mIoU@5", "BIoU")),
        ("NVOS", nv, ("mIoU", "BIoU")),
    ]:
        for mn in mlist:
            def _f(k: str) -> str:
                w = s[mn][k]
                return f"{w['mean_diff']:+.2f} (`p={w['p_value']:.4f}`)"
            md.append(
                f"| {ds_name} | {mn} | {_f('wilcoxon_b3_vs_noprior')} | {_f('wilcoxon_b3_vs_v2')} | "
                f"{_f('wilcoxon_b3_vs_flashsplat')} | {_f('wilcoxon_b3_vs_sam2_prop')} | {_f('wilcoxon_b3_vs_k0')} |"
            )

    md += [
        "",
        f"## 表 3：100 次点击分项延迟（`{latency['scene']}`, `{latency['gpu']}`, `{latency['resolution']}`）",
        "",
        "| 模块 | P50 (ms) | P95 (ms) | Mean (ms) |",
        "|---|---:|---:|---:|",
    ]
    for k, lbl in [
        ("sam2_cached_view_ms", "SAM2 (cached view)"),
        ("sam2_new_view_ms", "SAM2 (new view)"),
        ("ray_attribution_ms", "Top-K ray attribution"),
        ("map_solve_ms", "3D semantic-spatial MAP solve"),
        ("render_mask_ms", "Mask render"),
        ("total_cached_view_ms", "**Total (cached view)**"),
        ("total_new_view_ms", "**Total (new view)**"),
    ]:
        d = latency[k]
        md.append(f"| {lbl} | {d['p50']:.2f} | {d['p95']:.2f} | {d['mean']:.2f} |")

    if tw is not None:
        md += [
            "",
            "## 表 4：C1' 实测 EM(π) 迭代步数退化（`spinnerf/1` 5-fold 线性探针平衡准确率 %）",
            "",
            "| 方法 / 步数 | All (%) | Boundary (%) | Floater (%) |",
            "|---|---:|---:|---:|",
            f"| LUDVIG(cont) | {tw['ludvig_cont']['all']*100:.2f} | {tw['ludvig_cont']['boundary']*100:.2f} | {tw['ludvig_cont']['floater']*100:.2f} |",
            f"| LUDVIG(pi) | {tw['ludvig_pi']['all']*100:.2f} | {tw['ludvig_pi']['boundary']*100:.2f} | {tw['ludvig_pi']['floater']*100:.2f} |",
        ]
        for t in sorted(int(k) for k in tw["em_pi"].keys()):
            r = tw["em_pi"][str(t)]
            md.append(f"| EM(pi) T={t} | {r['all']*100:.2f} | {r['boundary']*100:.2f} | {r['floater']*100:.2f} |")

    if t7 is not None:
        md += [
            "",
            "## 表 5：统一视角特例自洽性检查（`spinnerf/1`，非官方代码对比）",
            "",
            "| 方法 | 活跃高斯数 | 皮尔逊相关系数 $r$ | MAE | 掩码一致性 / IoU |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, lbl in [("ludvig", "LUDVIG"), ("flashsplat", "FlashSplat (voting)"), ("b3seg", "$\\text{B}^3$-Seg (Beta-Bernoulli)")]:
            r = t7[k]
            md.append(f"| {lbl} | {r['n_active']:,} | {r['pearson_r']:.6f} | {r['mae']:.2e} | {r['mask_iou']:.4f} |")

    md += [
        "",
        "## 失败案例与事前同卵物体统计",
        "",
        f"- 测试集总对象：{fail['total_test_objects']}，未达 IoU 85%：{fail['fail_iou85_count']}（`{fail['fail_iou85_rate_pct']}%`）。",
        f"- 事前登记同卵物体（`figurines` 中 `green/red apple`, `green/red toy chair`）：{fail['sibling_total']}，失败数：{fail['sibling_fail_count']}（`{fail['sibling_fail_rate_pct']}%`）。",
        "",
        "## 生成图表",
        "- `figs/noc_curves_test.png`",
        "- `figs/ablation_bars_test.png`",
        "- `figs/latency_breakdown.png`",
        "- `viewer_demo.mp4`（由 `scripts/record_viewer_demo.py` 生成）",
    ]
    (out / "paper_final.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 2. LaTeX booktabs tables (auto-generated from frozen JSON)
    tex = [
        "% Auto-generated by scripts/build_paper_b5.py from frozen B4 JSON",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Held-out test benchmark on SPIn-NeRF ($n=7$), LERF-Mask ($n=13$), and NVOS ($n=6$). Fast methods use 3 click-perturbation seeds; heavy baselines (LUDVIG GraphDiff, SAM2Prop) use seed 0.}",
        "\\label{tab:main_test}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l|cccc|cccc|cc|c}",
        "\\toprule",
        " & \\multicolumn{4}{c|}{SPIn-NeRF ($n=7$)} & \\multicolumn{4}{c|}{LERF-Mask ($n=13$)} & \\multicolumn{2}{c|}{NVOS ($n=6$)} & Latency \\\\",
        "Method & NoC@85 $\\downarrow$ & mIoU@1 $\\uparrow$ & mIoU@5 $\\uparrow$ & BIoU $\\uparrow$ & NoC@85 $\\downarrow$ & mIoU@1 $\\uparrow$ & mIoU@5 $\\uparrow$ & BIoU $\\uparrow$ & mIoU $\\uparrow$ & Acc $\\uparrow$ & P50 (ms) $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for m in order:
        tlbl, _ = METHOD_LABELS[m]
        p50_med = float(np.median([sp["latency_ms"][m]["p50"], lm["latency_ms"][m]["p50"], nv["latency_ms"][m]["p50"]]))
        tex.append(
            f"{tlbl} & {sp['NoC@85'][m]['mean']:.2f} & {sp['mIoU@1'][m]['mean']:.2f} & "
            f"{sp['mIoU@5'][m]['mean']:.2f} & {sp['BIoU'][m]['mean']:.2f} & "
            f"{lm['NoC@85'][m]['mean']:.2f} & {lm['mIoU@1'][m]['mean']:.2f} & "
            f"{lm['mIoU@5'][m]['mean']:.2f} & {lm['BIoU'][m]['mean']:.2f} & "
            f"{nv['mIoU'][m]['mean']:.2f} & {nv['PixelAcc'][m]['mean']:.2f} & {p50_med:.1f} \\\\"
        )
    tex += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{100-click latency breakdown on {latency['scene']} ({latency['gpu']}, shared load).}}",
        "\\label{tab:latency}",
        "\\begin{tabular}{l|ccc}",
        "\\toprule",
        "Component & P50 (ms) & P95 (ms) & Mean (ms) \\\\",
        "\\midrule",
    ]
    for k, lbl in [
        ("sam2_cached_view_ms", "SAM2 (cached view)"),
        ("sam2_new_view_ms", "SAM2 (new view)"),
        ("ray_attribution_ms", "Top-$K$ ray attribution"),
        ("map_solve_ms", "3D MAP solve"),
        ("render_mask_ms", "Mask render"),
        ("total_cached_view_ms", "\\textbf{Total (cached view)}"),
        ("total_new_view_ms", "\\textbf{Total (new view)}"),
    ]:
        d = latency[k]
        tex.append(f"{lbl} & {d['p50']:.2f} & {d['p95']:.2f} & {d['mean']:.2f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (out / "paper_final.tex").write_text("\n".join(tex), encoding="utf-8")

    # 3. Figures
    _plot_noc_curves(metrics, fig_dir / "noc_curves_test.png")
    _plot_latency_breakdown(latency, fig_dir / "latency_breakdown.png")
    _plot_ablation_bars(metrics, fig_dir / "ablation_bars_test.png")
    print(f"Saved B5 paper tables and figures to {out}")


if __name__ == "__main__":
    main()
