"""Termination-probability accumulation and single-pixel ray weights via gsplat."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from ifseg.data.base import Camera
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import crop_camera, rasterize


def scaled_hw(cam: Camera, downscale: int = 1) -> tuple[int, int]:
    """Return ``(H, W)`` corresponding to ``cam`` under integer ``downscale``."""
    if downscale <= 1:
        return int(cam.height), int(cam.width)
    return max(1, int(cam.height // downscale)), max(1, int(cam.width // downscale))


def accumulate(
    gs: GaussianModel,
    cams: list[Camera],
    g_fn: Callable[[Camera], Tensor],
    D: int,
    downscale: int = 1,
    chunk_D: int = 64,
) -> Tensor:
    """Accumulate per-Gaussian weighted pixel functions across cameras.

    Computes ``acc[i, d] = sum_{cam, p} w_i(p) * g_fn(cam)[p, d]`` using the
    linear rasterization gradient trick (``backgrounds=0``, ``sh_degree=None``,
    ``classic`` mode).

    Args:
        gs: :class:`GaussianModel` on CUDA device (``N`` Gaussians).
        cams: Cameras to accumulate over.
        g_fn: Callable receiving a :class:`Camera` (with ``width, height`` already
            at full resolution; returned tensor must match scaled ``[H, W, D]``).
        D: Feature/channel dimension.
        downscale: Integer spatial downscale factor (``>= 1``).
        chunk_D: Maximum channels per rasterization pass.

    Returns:
        Tensor of shape ``[N, D]``, dtype ``torch.float32`` on ``gs.device``.
    """
    device = gs.device
    N = gs.num_gaussians
    acc = torch.zeros((N, D), device=device, dtype=torch.float32)

    with torch.enable_grad():
        for cam in cams:
            H, W = scaled_hw(cam, downscale)
            g = g_fn(cam).to(device=device, dtype=torch.float32)
            if g.shape != (H, W, D):
                raise ValueError(
                    f"g_fn({cam.name}) returned shape {tuple(g.shape)}, expected {(H, W, D)}."
                )

            for start in range(0, D, chunk_D):
                end = min(D, start + chunk_D)
                dc = end - start
                x = torch.zeros((N, dc), device=device, dtype=torch.float32, requires_grad=True)
                out = rasterize(gs, cam, colors=x, downscale=downscale)
                loss = (out.image * g[..., start:end]).sum()
                loss.backward()
                assert x.grad is not None
                acc[:, start:end] += x.grad.detach()

    return acc


def ray_weights(
    gs: GaussianModel,
    cam: Camera,
    pixel_xy: tuple[int, int],
    crop_size: int = 16,
) -> Tensor:
    """Compute termination probabilities ``w_i(p*)`` for a single pixel ``(x, y)``.

    Uses :func:`crop_camera` around ``pixel_xy`` to restrict rasterization to a
    ``crop_size x crop_size`` patch (default 16x16, one gsplat tile).

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        cam: Source :class:`Camera`.
        pixel_xy: Pixel coordinates ``(x, y)`` with ``0 <= x < cam.width`` and
            ``0 <= y < cam.height``.
        crop_size: Virtual crop patch size in pixels (even integer, default 16).

    Returns:
        Tensor of shape ``[N]``, dtype ``torch.float32`` on ``gs.device``.
    """
    px, py = int(pixel_xy[0]), int(pixel_xy[1])
    if not (0 <= px < cam.width and 0 <= py < cam.height):
        raise ValueError(
            f"pixel_xy={(px, py)} out of bounds for camera size {(cam.width, cam.height)}."
        )

    patched = crop_camera(cam, (px, py), size=crop_size)
    cx_local = crop_size // 2
    cy_local = crop_size // 2

    device = gs.device
    N = gs.num_gaussians
    with torch.enable_grad():
        x = torch.zeros((N, 1), device=device, dtype=torch.float32, requires_grad=True)
        out = rasterize(gs, patched, colors=x, downscale=1)
        out.image[cy_local, cx_local, 0].backward()
        assert x.grad is not None
        return x.grad[:, 0].detach()
