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


def fit_click_model(
    clicks: list[Click],
    feats: Tensor,
    rho: float = 0.05,
    lam: float = 0.01,
    lbfgs_steps: int = 50,
) -> Tensor:
    """Solve MAP logistic regression over ray-level multi-instance click likelihoods.

    Objective:
        ``-sum_k [l_k log P_k(theta) + (1 - l_k) log(1 - P_k(theta))] + lam ||theta - theta0||^2``
    where ``P_k(theta) = sum_i r_{ik} sigmoid(theta[:-1]^T f_i + theta[-1])``.

    Only active Gaussians appearing in at least one click are gathered for optimization,
    which produces the exact same solution as optimizing over all ``N`` Gaussians while
    keeping LBFGS runtime independent of scene size ``N``.
    """
    D = int(feats.shape[1])
    device = feats.device
    theta0 = default_theta0(D, rho=rho, device=device)
    if not clicks:
        return theta0

    active_ids = torch.unique(torch.cat([c.indices for c in clicks], dim=0))
    id_map = torch.full((feats.shape[0],), -1, dtype=torch.long, device=device)
    id_map[active_ids] = torch.arange(active_ids.numel(), device=device, dtype=torch.long)

    U = int(active_ids.numel())
    K_clicks = len(clicks)
    R = torch.zeros((K_clicks, U), device=device, dtype=torch.float32)
    labels = torch.empty((K_clicks,), device=device, dtype=torch.float32)
    for k, clk in enumerate(clicks):
        local_idx = id_map[clk.indices]
        R[k].index_add_(0, local_idx, clk.responsibilities.to(device=device, dtype=torch.float32))
        labels[k] = 1.0 if clk.positive else 0.0

    X_act = feats[active_ids].to(device=device, dtype=torch.float32)  # [U, D]
    theta = theta0.clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [theta],
        lr=1.0,
        max_iter=int(lbfgs_steps),
        line_search_fn="strong_wolfe",
    )

    def _closure() -> Tensor:
        opt.zero_grad()
        logits = X_act @ theta[:-1] + theta[-1]
        s = torch.sigmoid(logits)
        P = (R @ s).clamp(1e-6, 1.0 - 1e-6)
        nll = -(labels * torch.log(P) + (1.0 - labels) * torch.log(1.0 - P)).sum()
        reg = float(lam) * ((theta - theta0) ** 2).sum()
        loss = nll + reg
        loss.backward()
        return loss

    opt.step(_closure)
    return theta.detach()


@torch.no_grad()
def score_gaussians(feats: Tensor, theta: Tensor) -> Tensor:
    """Compute foreground probability ``s_i = sigmoid(theta[:-1]^T f_i + theta[-1])``."""
    logits = feats @ theta[:-1] + theta[-1]
    return torch.sigmoid(logits)
