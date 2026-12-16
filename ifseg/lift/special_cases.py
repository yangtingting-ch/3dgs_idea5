"""Numerical verification of LUDVIG, FlashSplat, and B3-Seg as special cases of IFSeg."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import accumulate, scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.lift.em import lift_em
from ifseg.lift.ludvig import lift_ludvig_pi


@dataclass
class SpecialCaseReport:
    """Comparison metrics between a baseline formulation and its IFSeg special case."""

    target: str
    pearson_r: float
    mae: float
    max_diff: float
    mask_iou: float
    n_gaussians: int
    n_active: int
    notes: str = ""


def _pearson_r(a: Tensor, b: Tensor) -> float:
    """Compute Pearson correlation coefficient between two 1D tensors."""
    a_f = a.reshape(-1).to(torch.float64)
    b_f = b.reshape(-1).to(torch.float64)
    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    denom = a_c.norm() * b_c.norm()
    if float(denom) < 1e-12:
        return 1.0 if float((a_f - b_f).abs().max()) < 1e-6 else 0.0
    return float((a_c * b_c).sum() / denom)


def _binary_iou(a: Tensor, b: Tensor) -> float:
    """Compute IoU between two boolean tensors."""
    inter = float((a & b).sum().item())
    union = float((a | b).sum().item())
    return inter / union if union > 0.0 else 1.0


def _accumulate_mask_and_weight(
    gs: GaussianModel,
    cams: list[Camera],
    mask_fn: Callable[[Camera], Tensor],
    downscale: int,
) -> tuple[Tensor, Tensor]:
    """Return per-Gaussian ``(fg_weight, total_weight)`` across ``cams``."""
    device = gs.device

    def _fg_fn(cam: Camera) -> Tensor:
        return mask_fn(cam).to(device=device, dtype=torch.float32).unsqueeze(-1)

    def _ones_fn(cam: Camera) -> Tensor:
        h, w = scaled_hw(cam, downscale)
        return torch.ones((h, w, 1), device=device, dtype=torch.float32)

    fg_w = accumulate(gs, cams, _fg_fn, D=1, downscale=downscale, chunk_D=1)[:, 0]
    tot_w = accumulate(gs, cams, _ones_fn, D=1, downscale=downscale, chunk_D=1)[:, 0]
    return fg_w, tot_w


def _em_binary_special_case(
    gs: GaussianModel,
    scene: Scene,
    mask_fn: Callable[[Camera], Tensor],
    a0: float = 1.0,
    T: int = 1,
    use_bg: bool = False,
    downscale: int = 2,
) -> Tensor:
    """Run ``lift_em`` with ``M=2`` and binary ``pi_p = [1 - M_p, M_p]``, returning ``q[:, 1]``."""
    protos = torch.eye(2, device=gs.device, dtype=torch.float32)

    def _pi_fn(cam: Camera) -> Tensor:
        m = mask_fn(cam).to(device=gs.device, dtype=torch.float32)
        return torch.stack([1.0 - m, m], dim=-1)

    res = lift_em(
        gs,
        scene,
        protos=protos,
        beta=1.0,
        a0=a0,
        T=T,
        use_bg=use_bg,
        downscale=downscale,
        pi_fn=_pi_fn,
    )
    return res.q[:, 1]


def verify_ludvig_special_case(
    gs: GaussianModel,
    scene: Scene,
    protos: Tensor,
    beta: float = 20.0,
    downscale: int = 2,
    teacher_dir: str | None = None,
    pi_fn: Callable[[Camera], Tensor] | None = None,
) -> SpecialCaseReport:
    """Verify LUDVIG(pi) == EM(T=1, a0=1.0, use_bg=False) under uniform init."""
    if pi_fn is None:
        q_ludvig = lift_ludvig_pi(
            gs, scene, protos=protos, beta=beta, downscale=downscale, teacher_dir=teacher_dir
        )
    else:
        M = int(protos.shape[0])
        train_cams = scene.cameras_by_split("train")
        num = accumulate(gs, train_cams, pi_fn, D=M, downscale=downscale, chunk_D=64)
        den = accumulate(
            gs,
            train_cams,
            lambda c: torch.ones((*scaled_hw(c, downscale), 1), device=gs.device, dtype=torch.float32),
            D=1,
            downscale=downscale,
            chunk_D=1,
        )
        valid = den[:, 0] > 1e-8
        q_ludvig = torch.full_like(num, 1.0 / M)
        q_ludvig[valid] = num[valid] / den[valid]

    res_em = lift_em(
        gs,
        scene,
        protos=protos,
        beta=beta,
        a0=1.0,
        T=1,
        use_bg=False,
        downscale=downscale,
        teacher_dir=teacher_dir,
        pi_fn=pi_fn,
    )
    q_em = res_em.q

    active = res_em.N > 1e-5
    a_act = q_ludvig[active]
    b_act = q_em[active]
    r = _pearson_r(a_act, b_act)
    mae = float((a_act - b_act).abs().mean().item())
    max_diff = float((a_act - b_act).abs().max().item())
    argmax_match = float((a_act.argmax(dim=-1) == b_act.argmax(dim=-1)).float().mean().item())
    return SpecialCaseReport(
        target="ludvig",
        pearson_r=r,
        mae=mae,
        max_diff=max_diff,
        mask_iou=argmax_match,
        n_gaussians=int(gs.num_gaussians),
        n_active=int(active.sum().item()),
        notes="EM(T=1, a0=1.0, use_bg=False) vs LUDVIG(pi); minor diff on real scenes from 1/alpha_p pixel normalization.",
    )


def verify_flashsplat_special_case(
    gs: GaussianModel,
    scene: Scene,
    mask_fn: Callable[[Camera], Tensor],
    downscale: int = 2,
    threshold: float = 0.5,
) -> SpecialCaseReport:
    """Verify FlashSplat weighted-voting mask lifting vs IFSeg M=2, T=1 special case."""
    train_cams = scene.cameras_by_split("train")
    fg_w, tot_w = _accumulate_mask_and_weight(gs, train_cams, mask_fn, downscale=downscale)
    active = tot_w > 1e-6

    # FlashSplat weighted voting score in [0, 1]: P_fg = fg_w / tot_w (> 0.5 <=> signed vote > 0)
    p_flash = torch.zeros_like(tot_w)
    p_flash[active] = fg_w[active] / tot_w[active]

    p_ifseg = _em_binary_special_case(
        gs, scene, mask_fn=mask_fn, a0=1.0, T=1, use_bg=False, downscale=downscale
    )

    r = _pearson_r(p_flash[active], p_ifseg[active])
    mae = float((p_flash[active] - p_ifseg[active]).abs().mean().item())
    max_diff = float((p_flash[active] - p_ifseg[active]).abs().max().item())
    iou = _binary_iou(p_flash[active] > threshold, p_ifseg[active] > threshold)
    return SpecialCaseReport(
        target="flashsplat",
        pearson_r=r,
        mae=mae,
        max_diff=max_diff,
        mask_iou=iou,
        n_gaussians=int(gs.num_gaussians),
        n_active=int(active.sum().item()),
        notes="FlashSplat weighted-voting (fg_w/tot_w > 0.5) vs IFSeg(M=2, T=1, a0=1.0, use_bg=False).",
    )


def verify_b3seg_special_case(
    gs: GaussianModel,
    scene: Scene,
    mask_fn: Callable[[Camera], Tensor],
    alpha0: float = 1.0,
    beta0: float = 1.0,
    downscale: int = 2,
) -> SpecialCaseReport:
    """Verify B3-Seg sequential Beta-Bernoulli update vs IFSeg M=2, T=1, a0=1+alpha0."""
    train_cams = scene.cameras_by_split("train")
    alpha_post = torch.full((gs.num_gaussians,), float(alpha0), device=gs.device, dtype=torch.float32)
    beta_post = torch.full((gs.num_gaussians,), float(beta0), device=gs.device, dtype=torch.float32)

    # Sequential per-view Bayesian update exactly matching B3-Seg's observation model
    for cam in train_cams:
        fg_v, tot_v = _accumulate_mask_and_weight(gs, [cam], mask_fn, downscale=downscale)
        alpha_post = alpha_post + fg_v
        beta_post = beta_post + (tot_v - fg_v).clamp_min(0.0)

    p_b3seg = alpha_post / (alpha_post + beta_post).clamp_min(1e-8)

    # IFSeg M=2, T=1, symmetric Dirichlet prior a0 = 1 + alpha0
    p_ifseg = _em_binary_special_case(
        gs, scene, mask_fn=mask_fn, a0=1.0 + float(alpha0), T=1, use_bg=False, downscale=downscale
    )

    active = (alpha_post + beta_post) > (alpha0 + beta0 + 1e-6)
    r = _pearson_r(p_b3seg[active], p_ifseg[active])
    mae = float((p_b3seg[active] - p_ifseg[active]).abs().mean().item())
    max_diff = float((p_b3seg[active] - p_ifseg[active]).abs().max().item())
    iou = _binary_iou(p_b3seg[active] > 0.5, p_ifseg[active] > 0.5)
    return SpecialCaseReport(
        target="b3seg",
        pearson_r=r,
        mae=mae,
        max_diff=max_diff,
        mask_iou=iou,
        n_gaussians=int(gs.num_gaussians),
        n_active=int(active.sum().item()),
        notes="B3-Seg sequential Beta-Bernoulli posterior mean vs IFSeg(M=2, T=1, a0=1+alpha0, use_bg=False).",
    )
