"""MAP optimization over ray-level click likelihoods and Gaussian scoring."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor

from ifseg.interact.clicks import Click


def default_theta0(dim: int, rho: float = 0.05, device: torch.device | str = "cuda") -> Tensor:
    """Return prior parameter vector ``theta0 = [0, ..., 0, logit(rho)]`` of shape ``[dim + 1]``."""
    rho_clamped = min(max(float(rho), 1e-6), 1.0 - 1e-6)
    theta0 = torch.zeros((dim + 1,), device=device, dtype=torch.float32)
    theta0[-1] = math.log(rho_clamped / (1.0 - rho_clamped))
    return theta0


def fit_click_model(
    clicks: list[Click],
    feats: Tensor,
    rho: float = 0.05,
    lam: float = 0.01,
    bias_lam: float | None = None,
    lbfgs_steps: int = 50,
) -> Tensor:
    """Solve MAP logistic regression over ray-level multi-instance click likelihoods.

    Objective:
        ``-sum_k [l_k log P_k(theta) + (1 - l_k) log(1 - P_k(theta))]``
        ``+ lam ||theta[:-1] - theta0[:-1]||^2 + bias_lam (theta[-1] - theta0[-1])^2``
    where ``P_k(theta) = sum_i r_{ik} sigmoid(theta[:-1]^T f_i + theta[-1])``.

    Gathers only active Gaussians appearing in ``clicks`` and solves L-BFGS-B on CPU
    in float64, giving exact optimization without GPU kernel-launch overhead (< 3 ms).
    """
    D = int(feats.shape[1])
    device = feats.device
    theta0 = default_theta0(D, rho=rho, device=device)
    if not clicks:
        return theta0

    b_lam = float(bias_lam) if bias_lam is not None else max(float(lam) * 10.0, 0.1)

    all_idx = torch.cat([c.indices for c in clicks], dim=0)
    active_ids, inv = torch.unique(all_idx, sorted=False, return_inverse=True)
    U = int(active_ids.numel())
    K_clicks = len(clicks)

    R_gpu = torch.zeros((K_clicks, U), device=device, dtype=torch.float32)
    labels_np = np.empty((K_clicks,), dtype=np.float64)
    offset = 0
    for k, clk in enumerate(clicks):
        n_c = int(clk.indices.numel())
        local_idx = inv[offset : offset + n_c]
        R_gpu[k].index_add_(0, local_idx, clk.responsibilities.to(device=device, dtype=torch.float32))
        labels_np[k] = 1.0 if clk.positive else 0.0
        offset += n_c

    X_np = feats[active_ids].detach().cpu().numpy().astype(np.float64)  # [U, D]
    R_np = R_gpu.detach().cpu().numpy().astype(np.float64)             # [K, U]
    theta0_np = theta0.detach().cpu().numpy().astype(np.float64)       # [D + 1]

    def _loss_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        w = th[:-1]
        b = th[-1]
        logits = np.clip(X_np @ w + b, -40.0, 40.0)
        s = 1.0 / (1.0 + np.exp(-logits))           # [U]
        P = np.clip(R_np @ s, 1e-7, 1.0 - 1e-7)     # [K]

        nll = -np.sum(labels_np * np.log(P) + (1.0 - labels_np) * np.log(1.0 - P))
        diff_w = w - theta0_np[:-1]
        diff_b = b - theta0_np[-1]
        loss = float(nll + lam * np.dot(diff_w, diff_w) + b_lam * (diff_b * diff_b))

        # d(nll)/dP_k = (P_k - l_k) / (P_k (1 - P_k))
        dP = (P - labels_np) / (P * (1.0 - P))      # [K]
        ds = (R_np.T @ dP) * (s * (1.0 - s))        # [U]
        grad = np.empty_like(th)
        grad[:-1] = X_np.T @ ds + 2.0 * lam * diff_w
        grad[-1] = np.sum(ds) + 2.0 * b_lam * diff_b
        return loss, grad

    res = minimize(
        _loss_and_grad,
        theta0_np.copy(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(lbfgs_steps), "ftol": 1e-9, "gtol": 1e-6},
    )
    return torch.from_numpy(res.x.astype(np.float32)).to(device=device)


@torch.no_grad()
def score_gaussians(feats: Tensor, theta: Tensor) -> Tensor:
    """Compute foreground probability ``s_i = sigmoid(theta[:-1]^T f_i + theta[-1])``."""
    logits = feats @ theta[:-1] + theta[-1]
    return torch.sigmoid(logits)
