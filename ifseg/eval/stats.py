"""Statistical evaluation utilities: bootstrap 95% CI, paired Wilcoxon test, and split loader."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import yaml
from scipy import stats


def load_splits(path: str | Path = "configs/splits.yaml") -> dict[str, dict[str, list[str]]]:
    """Load locked dev/test scene splits from YAML."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan")}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "std": std}


def paired_wilcoxon(vals_a: Sequence[float], vals_b: Sequence[float]) -> dict[str, float]:
    """Run two-sided paired Wilcoxon signed-rank test on ``vals_a`` vs ``vals_b``."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired arrays must have the same non-empty shape.")
    diff = a - b
    mean_diff = float(diff.mean())
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "stat": 0.0, "p_value": 1.0, "n": int(a.size)}
    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "mean_diff": mean_diff,
        "stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "n": int(a.size),
    }
