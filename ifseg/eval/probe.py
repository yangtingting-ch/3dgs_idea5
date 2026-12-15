"""Oracle 5-fold linear probe evaluating Gaussian feature separability."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch import Tensor


def _fit_balanced_logistic_gpu(
    X_train: Tensor,
    y_train: Tensor,
    C: float = 1.0,
    max_iter: int = 80,
) -> tuple[Tensor, Tensor]:
    """Fit L2-regularized balanced binary logistic regression on GPU via LBFGS."""
    device = X_train.device
    D = X_train.shape[1]
    n_pos = float((y_train == 1).sum().item())
    n_neg = float((y_train == 0).sum().item())
    n_tot = n_pos + n_neg
    w_pos = n_tot / (2.0 * max(n_pos, 1.0))
    w_neg = n_tot / (2.0 * max(n_neg, 1.0))
    sample_weights = torch.where(y_train > 0.5, w_pos, w_neg)

    w = torch.zeros((D,), device=device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros((1,), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
    reg = 0.5 / (float(C) * max(n_tot, 1.0))

    def _closure() -> Tensor:
        opt.zero_grad()
        logits = X_train @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y_train, weight=sample_weights, reduction="mean"
        )
        loss = bce + reg * (w * w).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach(), b.detach()


def eval_linear_probe(
    features: Tensor,
    labels: Tensor,
    valid: Tensor,
    boundary_mask: Tensor,
    floater_mask: Tensor,
    seed: int = 0,
    n_splits: int = 5,
    C: float = 10.0,
) -> dict[str, float]:
    """Evaluate 5-fold stratified logistic regression balanced accuracy on subsets.

    Args:
        features: Per-Gaussian feature/distribution matrix ``[N, D]``.
        labels: Binary ground-truth Gaussian labels ``[N]`` bool.
        valid: Non-ignore mask ``[N]`` bool.
        boundary_mask: Boundary subset mask ``[N]`` bool.
        floater_mask: Floater subset mask ``[N]`` bool.
        seed: Random seed for 5-fold split.

    Returns:
        Dict with keys ``'all'``, ``'boundary'``, ``'floater'`` (values in ``[0, 1]`` or ``nan``).
    """
    idx = torch.where(valid)[0]
    y_all = labels[idx].cpu().numpy().astype(int)
    n_pos = int((y_all == 1).sum())
    n_neg = int((y_all == 0).sum())
    if n_pos < n_splits or n_neg < n_splits:
        return {"all": float("nan"), "boundary": float("nan"), "floater": float("nan")}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_all = features[idx].to(device=device, dtype=torch.float32)
    # Standardize per-feature column to mean 0, unit std for stable optimization
    mean = X_all.mean(dim=0, keepdim=True)
    std = X_all.std(dim=0, keepdim=True).clamp_min(1e-6)
    X_all = (X_all - mean) / std
    y_gpu = labels[idx].to(device=device, dtype=torch.float32)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_pred = np.zeros(len(y_all), dtype=int)

    for tr_idx, va_idx in skf.split(np.zeros(len(y_all)), y_all):
        tr_t = torch.as_tensor(tr_idx, device=device, dtype=torch.long)
        va_t = torch.as_tensor(va_idx, device=device, dtype=torch.long)
        w, b = _fit_balanced_logistic_gpu(X_all[tr_t], y_gpu[tr_t], C=C)
        with torch.no_grad():
            logits = X_all[va_t] @ w + b
            oof_pred[va_idx] = (logits > 0.0).cpu().numpy().astype(int)

    def _safe_bacc(sub_mask_full: Tensor) -> float:
        sub = sub_mask_full[idx].cpu().numpy().astype(bool)
        if not sub.any():
            return float("nan")
        ys = y_all[sub]
        if len(np.unique(ys)) < 2:
            return float("nan")
        return float(balanced_accuracy_score(ys, oof_pred[sub]))

    return {
        "all": float(balanced_accuracy_score(y_all, oof_pred)),
        "boundary": _safe_bacc(boundary_mask),
        "floater": _safe_bacc(floater_mask),
    }
