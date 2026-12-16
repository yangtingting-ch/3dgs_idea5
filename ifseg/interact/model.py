"""MAP optimization over ray-level click likelihoods (linear, kernel, or hybrid)."""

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


def _kernel_basis(
    feats: Tensor,
    means: Tensor | None,
    clicks: list[Click],
    gamma_f: float,
    gamma_x_norm: float,
) -> Tensor:
    """Compute ``[N_sub, K_clicks]`` semantic-spatial RBF kernel matrix."""
    c_list = [
        c.center_feat if c.center_feat is not None else feats[c.indices[0]]
        for c in clicks
    ]
    C_mat = torch.stack(c_list, dim=0).to(device=feats.device, dtype=torch.float32)  # [K, D]
    k_exponent = float(gamma_f) * ((feats @ C_mat.T) - 1.0)
    if float(gamma_x_norm) > 0.0 and means is not None:
        x_list = [
            c.center_pos if c.center_pos is not None else means[c.indices[0]]
            for c in clicks
        ]
        X_mat = torch.stack(x_list, dim=0).to(device=feats.device, dtype=torch.float32)  # [K, 3]
        d2 = ((means[:, None, :] - X_mat[None, :, :]) ** 2).sum(dim=-1)
        k_exponent = k_exponent - float(gamma_x_norm) * d2
    return torch.exp(k_exponent.clamp_min(-40.0))


@torch.no_grad()
def fit_click_model(
    clicks: list[Click],
    feats: Tensor,
    means: Tensor | None = None,
    query_type: str = "hybrid",
    gamma_f: float = 6.0,
    gamma_x_norm: float = 0.0,
    rho: float = 0.05,
    lam: float = 0.01,
    bias_lam: float | None = None,
    lbfgs_steps: int = 50,
) -> Tensor:
    """Solve MAP logistic regression over ray-level multi-instance click likelihoods.

    Supports ``query_type`` in ``{"linear", "kernel", "hybrid"}``:
      - ``"linear"``: ``[f_i, 1]`` (``D + 1`` params)
      - ``"kernel"``: ``[phi_1(i), ..., phi_K(i), 1]`` (``K + 1`` params)
      - ``"hybrid"``: ``[f_i, phi_1(i), ..., phi_K(i), 1]`` (``D + K + 1`` params)
    """
    D = int(feats.shape[1])
    device = feats.device
    if query_type not in ("linear", "kernel", "hybrid"):
        raise ValueError(f"Unknown query_type: {query_type}")

    if not clicks:
        base_dim = 0 if query_type == "kernel" else D
        return default_theta0(base_dim, rho=rho, device=device)

    b_lam = float(bias_lam) if bias_lam is not None else max(float(lam) * 10.0, 0.1)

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
    M_act = means[active_ids].to(device=device, dtype=torch.float32) if means is not None else None

    if query_type == "linear":
        Phi = torch.cat([X_act, torch.ones((U, 1), device=device, dtype=torch.float32)], dim=-1)
    elif query_type == "kernel":
        phi = _kernel_basis(X_act, M_act, clicks, gamma_f=gamma_f, gamma_x_norm=gamma_x_norm)
        Phi = torch.cat([phi, torch.ones((U, 1), device=device, dtype=torch.float32)], dim=-1)
    else:  # hybrid
        phi = _kernel_basis(X_act, M_act, clicks, gamma_f=gamma_f, gamma_x_norm=gamma_x_norm)
        Phi = torch.cat([X_act, phi, torch.ones((U, 1), device=device, dtype=torch.float32)], dim=-1)

    P_dim = int(Phi.shape[1])
    theta0 = default_theta0(P_dim - 1, rho=rho, device=device)
    reg_vec = torch.full((P_dim,), float(lam), device=device, dtype=torch.float32)
    if query_type == "hybrid":
        reg_vec[:D] = float(lam) * 2.0
    reg_vec[-1] = b_lam

    theta = theta0.clone()
    n_iters = min(max(8, int(lbfgs_steps) // 5), 12)
    diag_reg = torch.diag(2.0 * reg_vec) + torch.eye(P_dim, device=device, dtype=torch.float32) * 1e-3

    def _eval_loss(th: Tensor) -> Tensor:
        logits = (Phi @ th).clamp(-40.0, 40.0)
        s = torch.sigmoid(logits)
        P = (R @ s).clamp(1e-6, 1.0 - 1e-6)
        nll = -(labels * torch.log(P) + (1.0 - labels) * torch.log(1.0 - P)).sum()
        diff = th - theta0
        return nll + (reg_vec * diff * diff).sum()

    cur_loss = _eval_loss(theta)
    for _ in range(n_iters):
        logits = (Phi @ theta).clamp(-40.0, 40.0)
        s = torch.sigmoid(logits)
        P = (R @ s).clamp(1e-6, 1.0 - 1e-6)
        inv_var = 1.0 / (P * (1.0 - P))
        J = (R * (s * (1.0 - s))[None, :]) @ Phi
        grad = J.T @ ((P - labels) * inv_var) + 2.0 * reg_vec * (theta - theta0)
        H = J.T @ (inv_var[:, None] * J) + diag_reg
        step = torch.linalg.solve(H, grad)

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
def score_gaussians(
    feats: Tensor,
    theta: Tensor,
    means: Tensor | None = None,
    clicks: list[Click] | None = None,
    query_type: str = "hybrid",
    gamma_f: float = 6.0,
    gamma_x_norm: float = 0.0,
) -> Tensor:
    """Compute foreground probability ``s_i`` for all ``N`` Gaussians."""
    if not clicks or query_type == "linear":
        logits = feats @ theta[:-1] + theta[-1] if theta.numel() > 1 else torch.full((feats.shape[0],), theta[-1], device=feats.device)
        return torch.sigmoid(logits)

    phi = _kernel_basis(feats, means, clicks, gamma_f=gamma_f, gamma_x_norm=gamma_x_norm)
    if query_type == "kernel":
        logits = phi @ theta[:-1] + theta[-1]
    else:  # hybrid
        D = int(feats.shape[1])
        logits = feats @ theta[:D] + phi @ theta[D:-1] + theta[-1]
    return torch.sigmoid(logits)
