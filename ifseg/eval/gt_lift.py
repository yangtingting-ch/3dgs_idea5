"""Lift 2D ground-truth object masks onto 3D Gaussians for oracle evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import Camera, ObjectGT, Scene
from ifseg.gs.accumulate import accumulate, scaled_hw
from ifseg.gs.model import GaussianModel


def lift_gt_labels(
    gs: GaussianModel,
    scene: Scene,
    obj: ObjectGT,
    downscale: int = 1,
    min_weight: float = 1e-3,
) -> tuple[Tensor, Tensor]:
    """Lift 2D GT masks of ``obj`` onto Gaussians via ``y_i = sum w*mask / sum w``.

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        scene: Target :class:`Scene`.
        obj: Target :class:`ObjectGT` with annotated masks.
        downscale: Spatial downscale factor.
        min_weight: Minimum accumulated weight ``W_i`` to be considered non-ignore.

    Returns:
        ``(labels [N] bool, valid [N] bool)`` on ``gs.device``.
    """
    cam_map = scene.camera_map()
    cams = [cam_map[name] for name in sorted(obj.masks.keys()) if name in cam_map]
    if not cams:
        raise ValueError(f"Object '{obj.object_id}' has no masks matching scene cameras.")

    device = gs.device

    def _g_fn(cam: Camera) -> Tensor:
        H, W = scaled_hw(cam, downscale)
        m = obj.masks[cam.name].to(device=device, dtype=torch.float32)
        if m.shape != (H, W):
            m = F.interpolate(m[None, None], size=(H, W), mode="nearest")[0, 0]
        ones = torch.ones_like(m)
        return torch.stack([m, ones], dim=-1)  # [H, W, 2]

    acc = accumulate(gs, cams, _g_fn, D=2, downscale=downscale, chunk_D=2)
    W_i = acc[:, 1]
    valid = W_i >= float(min_weight)
    y_soft = acc[:, 0] / W_i.clamp_min(1e-8)
    labels = y_soft >= 0.5
    return labels, valid
