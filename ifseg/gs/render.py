"""gsplat classic rasterization wrapper and camera cropping helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from gsplat import rasterization
from torch import Tensor

from ifseg.data.base import Camera
from ifseg.gs.model import GaussianModel


@dataclass
class RenderOut:
    """Output of :func:`rasterize`.

    Shapes:
      - ``image``: ``[H, W, D]`` float32
      - ``alpha``: ``[H, W, 1]`` float32
      - ``depth``: ``[H, W, 1]`` float32 or ``None``
    """

    image: Tensor
    alpha: Tensor
    depth: Tensor | None = None


def _scaled_camera_params(cam: Camera, downscale: int, device: torch.device) -> tuple[Tensor, Tensor, int, int]:
    """Return ``(viewmat [1,4,4], K [1,3,3], W, H)`` scaled by ``downscale``."""
    if downscale <= 1:
        W, H = int(cam.width), int(cam.height)
        K = cam.K.to(device=device, dtype=torch.float32).clone()
    else:
        W = max(1, int(cam.width // downscale))
        H = max(1, int(cam.height // downscale))
        K = cam.K.to(device=device, dtype=torch.float32).clone()
        sx = W / float(cam.width)
        sy = H / float(cam.height)
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
    viewmat = cam.viewmat.to(device=device, dtype=torch.float32)
    return viewmat[None], K[None], W, H


def rasterize(
    gs: GaussianModel,
    cam: Camera,
    colors: Tensor | None = None,
    downscale: int = 1,
    render_depth: bool = False,
) -> RenderOut:
    """Rasterize 3D Gaussians using gsplat ``classic`` mode with zero background.

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        cam: Target :class:`Camera`.
        colors: Optional per-Gaussian features ``[N, D]`` float32. When ``None``,
            renders RGB using ``gs.sh`` and ``gs.sh_degree``.
        downscale: Integer spatial downscale factor (``>= 1``).
        render_depth: If True, returns expected depth ``[H, W, 1]``.
    """
    device = gs.device
    viewmats, Ks, W, H = _scaled_camera_params(cam, downscale=downscale, device=device)

    if colors is None:
        feat = gs.sh
        sh_degree: int | None = gs.sh_degree
        render_mode = "RGB+ED" if render_depth else "RGB"
        renders, alphas, _ = rasterization(
            means=gs.means,
            quats=gs.quats,
            scales=gs.scales,
            opacities=gs.opacities,
            colors=feat,
            viewmats=viewmats,
            Ks=Ks,
            width=W,
            height=H,
            sh_degree=sh_degree,
            backgrounds=None,
            render_mode=render_mode,
            rasterize_mode="classic",
            packed=True,
        )
        if render_depth:
            image = renders[0, ..., :3]
            depth = renders[0, ..., 3:4]
        else:
            image = renders[0]
            depth = None
    else:
        feat = colors.to(device=device, dtype=torch.float32)
        renders, alphas, _ = rasterization(
            means=gs.means,
            quats=gs.quats,
            scales=gs.scales,
            opacities=gs.opacities,
            colors=feat,
            viewmats=viewmats,
            Ks=Ks,
            width=W,
            height=H,
            sh_degree=None,
            backgrounds=None,
            render_mode="RGB",
            rasterize_mode="classic",
            packed=True,
            channel_chunk=32,
        )
        image = renders[0]
        if render_depth:
            d_renders, _, _ = rasterization(
                means=gs.means,
                quats=gs.quats,
                scales=gs.scales,
                opacities=gs.opacities,
                colors=gs.sh[:, :1, :],
                viewmats=viewmats,
                Ks=Ks,
                width=W,
                height=H,
                sh_degree=0,
                backgrounds=None,
                render_mode="RGB+ED",
                rasterize_mode="classic",
                packed=True,
            )
            depth = d_renders[0, ..., 3:4]
        else:
            depth = None

    return RenderOut(image=image, alpha=alphas[0], depth=depth)


def crop_camera(cam: Camera, center_xy: tuple[int, int], size: int = 16) -> Camera:
    """Return a ``size x size`` virtual camera centered on ``center_xy = (x, y)``."""
    cx_pix, cy_pix = int(center_xy[0]), int(center_xy[1])
    x0 = cx_pix - size // 2
    y0 = cy_pix - size // 2
    K_crop = cam.K.clone().to(dtype=torch.float32)
    K_crop[0, 2] -= float(x0)
    K_crop[1, 2] -= float(y0)
    return Camera(
        name=f"{cam.name}_crop_{cx_pix}_{cy_pix}_{size}",
        K=K_crop,
        viewmat=cam.viewmat.clone(),
        width=int(size),
        height=int(size),
        image_path=cam.image_path,
        split=cam.split,
    )
