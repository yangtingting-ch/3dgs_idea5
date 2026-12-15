"""LUDVIG-style learning-free weighted-average feature lifting baseline."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import accumulate, scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.teacher.prototypes import soft_assign
from ifseg.teacher.sam2_features import load_features


def lift_mean(
    gs: GaussianModel,
    scene: Scene,
    g_fn: Callable[[Camera], Tensor],
    D: int,
    downscale: int = 1,
    chunk_D: int = 64,
) -> Tensor:
    """Lift pixel features to 3D Gaussians by termination-probability weighted average.

    Computes ``sum_{cam, p} w_i(p) * g(p) / sum_{cam, p} w_i(p)`` over training views.

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        scene: Target :class:`Scene`.
        g_fn: Callable mapping :class:`Camera` to ``[H, W, D]`` feature map.
        D: Feature dimension.
        downscale: Spatial downscale factor.
        chunk_D: Channel chunk size for :func:`accumulate`.

    Returns:
        Tensor of shape ``[N, D]``, dtype ``torch.float32`` on ``gs.device``.
    """
    train_cams = scene.cameras_by_split("train")
    device = gs.device

    num = accumulate(gs, train_cams, g_fn, D=D, downscale=downscale, chunk_D=chunk_D)
    denom = accumulate(
        gs,
        train_cams,
        lambda cam: torch.ones((*scaled_hw(cam, downscale), 1), device=device, dtype=torch.float32),
        D=1,
        downscale=downscale,
        chunk_D=1,
    )
    valid = denom[:, 0] > 1e-8
    out = torch.zeros_like(num)
    out[valid] = num[valid] / denom[valid]
    return out


def lift_ludvig_pi(
    gs: GaussianModel,
    scene: Scene,
    protos: Tensor,
    beta: float = 20.0,
    downscale: int = 2,
    teacher_dir: str | None = None,
) -> Tensor:
    """Lift pixel soft assignments ``pi_p`` via LUDVIG weighted mean into simplex ``[N, M]``."""
    M = int(protos.shape[0])
    protos_gpu = protos.to(device=gs.device, dtype=torch.float32)

    def _g_fn(cam: Camera) -> Tensor:
        hw = scaled_hw(cam, downscale)
        feat = load_features(scene, cam, hw, out_dir=teacher_dir).to(gs.device)
        return soft_assign(feat, protos_gpu, beta=beta)

    q = lift_mean(gs, scene, _g_fn, D=M, downscale=downscale, chunk_D=64)
    row_sum = q.sum(dim=-1, keepdim=True)
    uniform = torch.full_like(q, 1.0 / M)
    q = torch.where(row_sum > 1e-8, q / row_sum.clamp_min(1e-8), uniform)
    return q


def lift_ludvig_features(
    gs: GaussianModel,
    scene: Scene,
    pca_dim: int = 64,
    downscale: int = 2,
    teacher_dir: str | None = None,
) -> Tensor:
    """Lift continuous 64-D PCA teacher features via LUDVIG weighted mean and L2-normalize."""
    def _g_fn(cam: Camera) -> Tensor:
        hw = scaled_hw(cam, downscale)
        return load_features(scene, cam, hw, out_dir=teacher_dir).to(gs.device)

    feats = lift_mean(gs, scene, _g_fn, D=pca_dim, downscale=downscale, chunk_D=64)
    return F.normalize(feats, dim=-1, eps=1e-8)
