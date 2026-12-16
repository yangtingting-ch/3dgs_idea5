"""MAP optimization over ray-level click likelihoods and Gaussian scoring."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ifseg.interact.clicks import Click


def default_theta0(dim: int, rho: float = 0.05, device: torch.device | str = "cuda") -> Tensor:
    """Return prior parameter vector ``theta0 = [0, ..., 0, logit(rho)]`` of shape ``[dim + 1]``."""
    rho_clamped = min(max(float(rho), 1e-6), 1.0 - 1e-6)
    theta0 = torch.zeros((dim + 1,), device=device, dtype=torch.float32)
    theta0[-1] = math.log(rho_clamped / (1.0 - rho_clamped))
    return theta0


@torch.no_grad()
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

    Uses damped Gauss-Newton / Fisher scoring on the active Gaussian subset directly
    on GPU, solving only ``(D+1) x (D+1)`` linear systems with zero CPU-GPU syncs.
    """
    D = int(feats.shape[1])
    device = feats.device
    theta0 = default_theta0(D, rho=rho, device=device)
    if not clicks:
        return theta0

    b_lam = float(bias_lam) if bias_lam is not None else max(float(lam) * 10.0, 0.1)
    reg_vec = torch.full((D + 1,), float(lam), device=device, dtype=torch.float32)
    reg_vec[-1] = b_lam

    all_idx = torch.cat([c.indices for c in clicks], dim=0)
    active_ids, inv = torch.unique(all_idx, sorted=False, return_inverse=True)
    U = int(active_ids.numel())
    K_clicks = len(clicks)

    R = torch.zeros((K_clicks, U), device=device, dtype=torch.float32)
    labels = torch.empty((K_clicks,), device=device, dtype=torch.float32)
    offset = 0
    for k, clk in enumerate(clicks):
        n_c = int(clk.indices.numel())
        local_idx = inv[offset : offset + n_c]
        R[k].index_add_(0, local_idx, clk.responsibilities.to(device=device, dtype=torch.float32))
        labels[k] = 1.0 if clk.positive else 0.0
        offset += n_c

    X_act = feats[active_ids].to(device=device, dtype=torch.float32)
    X_aug = torch.cat([X_act, torch.ones((U, 1), device=device, dtype=torch.float32)], dim=-1)  # [U, D+1]

    theta = theta0.clone()
    n_iters = min(max(8, int(lbfgs_steps) // 5), 12)
    eye_d = torch.eye(D + 1, device=device, dtype=torch.float32) * 1e-3

    def _eval_loss(th: Tensor) -> Tensor:
        logits = (X_aug @ th).clamp(-40.0, 40.0)
        s = torch.sigmoid(logits)
        P = (R @ s).clamp(1e-6, 1.0 - 1e-6)
        nll = -(labels * torch.log(P) + (1.0 - labels) * torch.log(1.0 - P)).sum()
        diff = th - theta0
        return nll + (reg_vec * diff * diff).sum()

    cur_loss = _eval_loss(theta)
    diag_reg = torch.diag(2.0 * reg_vec) + eye_d
    for _ in range(n_iters):
        logits = (X_aug @ theta).clamp(-40.0, 40.0)
        s = torch.sigmoid(logits)
        P = (R @ s).clamp(1e-6, 1.0 - 1e-6)
        inv_var = 1.0 / (P * (1.0 - P))                               # [K]
        J = (R * (s * (1.0 - s))[None, :]) @ X_aug                    # [K, D+1]
        grad = J.T @ ((P - labels) * inv_var) + 2.0 * reg_vec * (theta - theta0)
        H = J.T @ (inv_var[:, None] * J) + diag_reg
        step = torch.linalg.solve(H, grad)

        # Zero-sync 2-point Armijo/damped step selection
        cand1 = theta - step
        l1 = _eval_loss(cand1)
        cand2 = theta - 0.5 * step
        l2 = _eval_loss(cand2)
        take1 = l1 <= cur_loss
        take2 = (~take1) & (l2 <= cur_loss)
        theta = torch.where(take1, cand1, torch.where(take2, cand2, theta - 0.25 * step))
        cur_loss = torch.where(take1, l1, torch.where(take2, l2, _eval_loss(theta)))

    return theta


@torch.no_grad()
def score_gaussians(feats: Tensor, theta: Tensor) -> Tensor:
    """Compute foreground probability ``s_i = sigmoid(theta[:-1]^T f_i + theta[-1])``."""
    logits = feats @ theta[:-1] + theta[-1]
    return torch.sigmoid(logits)
