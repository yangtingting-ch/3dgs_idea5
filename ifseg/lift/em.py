"""EM mixture distillation on 3D Gaussians with termination-probability weights."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.teacher.prototypes import soft_assign
from ifseg.teacher.sam2_features import default_teacher_dir, load_features


@dataclass
class EMResult:
    """Output of :func:`lift_em`.

    Attributes:
        q: Per-Gaussian prototype distribution ``[N, M]`` float32 on ``gs.device``.
        N: Per-Gaussian evidence (total responsibility) ``[N]`` float32 on ``gs.device``.
        loglik: Objective ``L(q)`` evaluated before iteration 0 and after each M-step.
        seconds: Total wall-clock runtime in seconds.
    """

    q: Tensor
    N: Tensor
    loglik: list[float]
    seconds: float


def _prepare_pi_cache(
    scene: Scene,
    cams: list[Camera],
    protos: Tensor,
    beta: float,
    downscale: int,
    teacher_dir: str | None,
    pi_fn: Callable[[Camera], Tensor] | None,
    device: torch.device,
) -> list[Tensor]:
    """Load/cache per-view 64x64 fp16 PCA features (or custom ``pi_fn`` maps) on CPU/GPU."""
    if pi_fn is not None:
        return [pi_fn(c).to(device=device, dtype=torch.float32) for c in cams]

    cache_dir = Path(teacher_dir) if teacher_dir is not None else default_teacher_dir(scene.dataset, scene.name)
    protos_gpu = protos.to(device=device, dtype=torch.float32)
    pi_list: list[Tensor] = []
    # Precompute low-res fp16 features -> upsample + soft_assign per view in fp16 on CPU to keep VRAM low
    for c in cams:
        H, W = scaled_hw(c, downscale)
        feat = load_features(scene, c, (H, W), out_dir=str(cache_dir)).to(device=device)
        pi = soft_assign(feat, protos_gpu, beta=beta)
        # Keep in fp16 on GPU if small, else CPU; 60 views * 283 * 504 * 64 * 2B ~ 1.1 GB
        pi_list.append(pi.to(dtype=torch.float16, device="cpu"))
    return pi_list


def lift_em(
    gs: GaussianModel,
    scene: Scene,
    protos: Tensor,
    beta: float = 20.0,
    a0: float = 1.0,
    T: int = 10,
    use_bg: bool = True,
    downscale: int = 2,
    init_q: Tensor | None = None,
    teacher_dir: str | None = None,
    pi_fn: Callable[[Camera], Tensor] | None = None,
) -> EMResult:
    """Distill 2D prototype soft assignments onto 3D Gaussians via EM.

    Maximizes the concave MAP objective:
        ``L(q) = sum_p log( sum_i w_i(p) <q_i, pi_p> + (1 - alpha_p)/M ) + (a0 - 1) sum log q_im``

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        scene: Target :class:`Scene`.
        protos: Prototype matrix ``[M, D]`` float32.
        beta: Soft-assignment inverse temperature.
        a0: Dirichlet concentration prior (``a0 >= 1.0``).
        T: Number of EM iterations.
        use_bg: Whether to include the uniform background likelihood ``(1 - alpha_p) / M``.
        downscale: Spatial downscale factor for rendering during EM.
        init_q: Optional initial distribution ``[N, M]``; defaults to uniform ``1 / M``.
        teacher_dir: Optional teacher cache directory override.
        pi_fn: Optional callable ``(Camera) -> [H, W, M]`` overriding teacher features (for tests).

    Returns:
        :class:`EMResult` containing ``q``, ``N``, ``loglik``, and ``seconds``.
    """
    if a0 < 1.0:
        raise ValueError(f"Dirichlet prior a0 must be >= 1.0, got {a0}.")

    device = gs.device
    num_gs = gs.num_gaussians
    M = int(protos.shape[0])
    train_cams = scene.cameras_by_split("train")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    pi_cache = _prepare_pi_cache(
        scene=scene,
        cams=train_cams,
        protos=protos,
        beta=beta,
        downscale=downscale,
        teacher_dir=teacher_dir,
        pi_fn=pi_fn,
        device=device,
    )

    if init_q is None:
        q = torch.full((num_gs, M), 1.0 / M, device=device, dtype=torch.float32)
    else:
        q = init_q.to(device=device, dtype=torch.float32).clone()
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    evidence = torch.zeros((num_gs,), device=device, dtype=torch.float32)
    loglik: list[float] = []

    def _prior_term(q_cur: Tensor) -> float:
        if a0 <= 1.0:
            return 0.0
        return float(((a0 - 1.0) * torch.log(q_cur.clamp_min(1e-12))).sum().item())

    for _it in range(T):
        A = torch.zeros((num_gs, M), device=device, dtype=torch.float32)
        ll_data = 0.0

        with torch.enable_grad():
            q_var = q.detach().clone().requires_grad_(True)
            for cam, pi_cpu in zip(train_cams, pi_cache):
                pi = pi_cpu.to(device=device, dtype=torch.float32)
                out = rasterize(gs, cam, colors=q_var, downscale=downscale)
                R = out.image  # [H, W, M]
                alpha = out.alpha[..., 0]  # [H, W]

                with torch.no_grad():
                    Z = (pi * R.detach()).sum(dim=-1)
                    if use_bg:
                        Z = Z + (1.0 - alpha.detach()).clamp_min(0.0) / float(M)
                    Z_safe = Z.clamp_min(1e-8)
                    ll_data += float(torch.log(Z_safe).sum().item())
                    g = pi / Z_safe[..., None]  # [H, W, M]

                if q_var.grad is not None:
                    q_var.grad.zero_()
                (R * g).sum().backward()
                assert q_var.grad is not None
                A += q_var.grad.detach()

        loglik.append(ll_data + _prior_term(q))

        # M-step and evidence N_i
        with torch.no_grad():
            qA = q * A
            evidence = qA.sum(dim=-1)
            numer = qA + (a0 - 1.0)
            denom = numer.sum(dim=-1, keepdim=True)
            q = torch.where(denom > 1e-12, numer / denom.clamp_min(1e-12), q)

    # Final log-likelihood after last M-step
    ll_final = 0.0
    with torch.no_grad():
        for cam, pi_cpu in zip(train_cams, pi_cache):
            pi = pi_cpu.to(device=device, dtype=torch.float32)
            out = rasterize(gs, cam, colors=q, downscale=downscale)
            Z = (pi * out.image).sum(dim=-1)
            if use_bg:
                Z = Z + (1.0 - out.alpha[..., 0]).clamp_min(0.0) / float(M)
            ll_final += float(torch.log(Z.clamp_min(1e-8)).sum().item())
    loglik.append(ll_final + _prior_term(q))

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return EMResult(q=q, N=evidence, loglik=loglik, seconds=elapsed)
