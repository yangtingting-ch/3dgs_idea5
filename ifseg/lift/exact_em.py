"""Task 9 exact E-step continuous vMF mixture distillation using top-K CUDA tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.cuda.topk import topk_weights
from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.teacher.sam2_features import default_teacher_dir, load_features


@dataclass
class ExactEMResult:
    """Output of :func:`lift_exact_em`.

    Attributes:
        f: Per-Gaussian L2-normalized continuous features ``[N, D]`` float32 on ``gs.device``.
        N: Per-Gaussian responsibility evidence ``[N]`` float32 on ``gs.device``.
        loglik: Objective ``L(f)`` evaluated before step 0 and after each M-step.
        seconds: Total wall-clock runtime in seconds.
    """

    f: Tensor
    N: Tensor
    loglik: list[float]
    seconds: float


def _prepare_view_cache(
    gs: GaussianModel,
    scene: Scene,
    cams: list[Camera],
    K: int,
    downscale: int,
    teacher_dir: str | None,
    feat_fn: Callable[[Camera], Tensor] | None,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Precompute per-camera top-K Gaussian weights and unit teacher features (on CPU fp16)."""
    cache_dir = Path(teacher_dir) if teacher_dir is not None else default_teacher_dir(scene.dataset, scene.name)
    cache: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    for cam in cams:
        H, W = scaled_hw(cam, downscale)
        tk = topk_weights(gs, cam, K=K, downscale=downscale)
        if feat_fn is not None:
            feat = feat_fn(cam).to(device=gs.device, dtype=torch.float32)
        else:
            feat = load_features(scene, cam, (H, W), out_dir=str(cache_dir)).to(gs.device)
        feat = F.normalize(feat, dim=-1, eps=1e-8)

        P = H * W
        ids_flat = tk.ids.reshape(P, K).to("cpu")
        ws_flat = tk.ws.reshape(P, K).to(dtype=torch.float16, device="cpu")
        wsum_flat = tk.ws.reshape(P, K).sum(dim=-1).clamp(0.0, 1.0).to(dtype=torch.float16, device="cpu")
        feat_flat = feat.reshape(P, -1).to(dtype=torch.float16, device="cpu")
        cache.append((ids_flat, ws_flat, wsum_flat, feat_flat))
    return cache


def lift_exact_em(
    gs: GaussianModel,
    scene: Scene,
    kappa: float = 10.0,
    T: int = 10,
    K: int = 16,
    use_bg: bool = True,
    c_bg: float = 1.0,
    prior_weight: float = 0.0,
    downscale: int = 2,
    init_f: Tensor | None = None,
    teacher_dir: str | None = None,
    feat_fn: Callable[[Camera], Tensor] | None = None,
) -> ExactEMResult:
    """Distill continuous teacher features onto 3D Gaussians via exact top-K vMF EM.

    Maximizes the log-likelihood (plus optional vMF prior toward ``f_0``):
        ``L(f) = sum_p log( sum_{k in topK(p)} w_{pk} exp(kappa <F_p, f_{i_pk}>) + (1 - sum_k w_{pk}) * c_bg )``
        ``       + prior_weight * sum_i <f_i, f_{i,0}>``

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        scene: Target :class:`Scene`.
        kappa: vMF concentration (inverse temperature) scaling cosine similarity.
        T: Number of EM iterations.
        K: Top-K Gaussians tracked per pixel by the CUDA kernel (default 16).
        use_bg: Whether to include unexplained ray weight ``(1 - sum_k w_{pk}) * c_bg``.
        c_bg: Background likelihood constant relative to ``exp(0) = 1.0``.
        prior_weight: Strength of unit-sphere vMF prior pulling toward initial ``f_0``.
        downscale: Spatial downscale factor.
        init_f: Optional initial features ``[N, D]``. Defaults to top-K weighted mean (LUDVIG init).
        teacher_dir: Optional teacher cache directory override.
        feat_fn: Optional callable ``(Camera) -> [H, W, D]`` overriding cached teacher features.

    Returns:
        :class:`ExactEMResult` containing ``f``, ``N``, ``loglik``, and ``seconds``.
    """
    device = gs.device
    num_gs = gs.num_gaussians
    train_cams = scene.cameras_by_split("train")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    view_cache = _prepare_view_cache(
        gs=gs,
        scene=scene,
        cams=train_cams,
        K=K,
        downscale=downscale,
        teacher_dir=teacher_dir,
        feat_fn=feat_fn,
    )
    D = int(view_cache[0][3].shape[-1])

    # Initialize f_0 via top-K weighted average (LUDVIG approximation) if init_f is None
    if init_f is None:
        f_acc = torch.zeros((num_gs, D), device=device, dtype=torch.float32)
        with torch.no_grad():
            for ids_cpu, ws_cpu, _, feat_cpu in view_cache:
                ids = ids_cpu.to(device=device, dtype=torch.long)
                ws = ws_cpu.to(device=device, dtype=torch.float32)
                feat = feat_cpu.to(device=device, dtype=torch.float32)
                for k in range(K):
                    id_k = ids[:, k]
                    w_k = ws[:, k]
                    valid = (id_k >= 0) & (w_k > 0.0)
                    if valid.any():
                        f_acc.index_add_(0, id_k[valid], w_k[valid, None] * feat[valid])
        norms = f_acc.norm(dim=-1, keepdim=True)
        f = torch.where(norms > 1e-8, f_acc / norms.clamp_min(1e-8), torch.zeros_like(f_acc))
    else:
        f = F.normalize(init_f.to(device=device, dtype=torch.float32), dim=-1, eps=1e-12)

    f_0 = f.clone()
    evidence = torch.zeros((num_gs,), device=device, dtype=torch.float32)
    loglik: list[float] = []
    log_c_bg = float(torch.log(torch.tensor(max(c_bg, 1e-12))).item())

    def _eval_and_estep(compute_m_stats: bool) -> tuple[float, Tensor, Tensor]:
        ll_total = 0.0
        f_num = torch.zeros((num_gs, D), device=device, dtype=torch.float32)
        ev_acc = torch.zeros((num_gs,), device=device, dtype=torch.float32)

        with torch.no_grad():
            for ids_cpu, ws_cpu, wsum_cpu, feat_cpu in view_cache:
                ids = ids_cpu.to(device=device, dtype=torch.long)
                ws = ws_cpu.to(device=device, dtype=torch.float32)
                wsum = wsum_cpu.to(device=device, dtype=torch.float32)
                feat = feat_cpu.to(device=device, dtype=torch.float32)

                valid = (ids >= 0) & (ws > 0.0)
                ids_safe = ids.clamp_min(0)

                # Gather f for top-K slots in chunks along K to bound VRAM
                # cos_sim: [P, K]
                cos_sim = torch.empty((ids.shape[0], K), device=device, dtype=torch.float32)
                for k in range(K):
                    fk = f[ids_safe[:, k]]
                    cos_sim[:, k] = (feat * fk).sum(dim=-1)

                log_w = torch.where(valid, torch.log(ws.clamp_min(1e-12)), torch.full_like(ws, -1e30))
                log_u = log_w + float(kappa) * cos_sim
                log_u = torch.where(valid, log_u, torch.full_like(log_u, -1e30))

                if use_bg:
                    w_bg = (1.0 - wsum).clamp_min(0.0)
                    bg_valid = w_bg > 1e-8
                    log_u_bg = torch.where(
                        bg_valid,
                        torch.log(w_bg.clamp_min(1e-12)) + log_c_bg,
                        torch.full_like(w_bg, -1e30),
                    )
                    m_max = torch.maximum(log_u.max(dim=-1).values, log_u_bg)
                    u_bg = torch.where(bg_valid, torch.exp(log_u_bg - m_max), torch.zeros_like(w_bg))
                else:
                    m_max = log_u.max(dim=-1).values
                    u_bg = torch.zeros_like(wsum)

                # Guard completely empty background pixels (when use_bg=False or m_max == -1e30)
                has_any = m_max > -1e20
                m_safe = torch.where(has_any, m_max, torch.zeros_like(m_max))
                u = torch.where(valid, torch.exp(log_u - m_safe[:, None]), torch.zeros_like(ws))
                Z_norm = u.sum(dim=-1) + u_bg
                ll_pix = torch.where(has_any & (Z_norm > 1e-20), m_safe + torch.log(Z_norm.clamp_min(1e-20)), torch.zeros_like(m_safe))
                ll_total += float(ll_pix.sum().item())

                if compute_m_stats:
                    r = u / Z_norm.clamp_min(1e-20)[:, None]  # [P, K]
                    for k in range(K):
                        vk = valid[:, k]
                        if vk.any():
                            ik = ids[vk, k]
                            rk = r[vk, k]
                            ev_acc.index_add_(0, ik, rk)
                            f_num.index_add_(0, ik, rk[:, None] * feat[vk])

        if prior_weight > 0.0:
            ll_total += float(prior_weight) * float((f * f_0).sum().item())
        return ll_total, f_num, ev_acc

    for _it in range(T):
        ll_cur, f_num, ev_acc = _eval_and_estep(compute_m_stats=True)
        loglik.append(ll_cur)
        evidence = ev_acc
        with torch.no_grad():
            if prior_weight > 0.0:
                f_num = f_num + float(prior_weight) * f_0
            norms = f_num.norm(dim=-1, keepdim=True)
            f = torch.where(norms > 1e-12, f_num / norms.clamp_min(1e-12), f)

    ll_final, _, _ = _eval_and_estep(compute_m_stats=False)
    loglik.append(ll_final)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return ExactEMResult(f=f, N=evidence, loglik=loglik, seconds=elapsed)
