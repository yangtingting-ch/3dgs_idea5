"""Diagnostic Gaussian subsets: boundary band and floater Gaussians."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import Camera, ObjectGT, Scene
from ifseg.gs.accumulate import accumulate, scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize


def _mask_boundary_band(mask: Tensor, radius: int = 3) -> Tensor:
    """Return boolean mask of pixels within ``radius`` pixels on both sides of contour."""
    m = mask.detach().cpu().numpy().astype(np.uint8)
    k = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(m, kernel) > 0
    ero = cv2.erode(m, kernel) > 0
    band = np.logical_and(dil, ~ero)
    return torch.from_numpy(band).to(device=mask.device, dtype=torch.bool)


def boundary_subset(
    gs: GaussianModel,
    scene: Scene,
    obj: ObjectGT,
    radius: int = 3,
    downscale: int = 1,
    min_weight: float = 1e-3,
) -> Tensor:
    """Identify Gaussians whose accumulated weight falls >50% inside GT boundary bands.

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        scene: Target :class:`Scene`.
        obj: Target :class:`ObjectGT`.
        radius: Boundary half-width in pixels (default 3 on each side).
        downscale: Spatial downscale factor.
        min_weight: Minimum weight to be considered visible.

    Returns:
        Boolean tensor ``[N]`` on ``gs.device``.
    """
    cam_map = scene.camera_map()
    cams = [cam_map[name] for name in sorted(obj.masks.keys()) if name in cam_map]
    device = gs.device

    def _g_fn(cam: Camera) -> Tensor:
        H, W = scaled_hw(cam, downscale)
        m = obj.masks[cam.name].to(dtype=torch.bool)
        if m.shape != (H, W):
            m = F.interpolate(m[None, None].float(), size=(H, W), mode="nearest")[0, 0] > 0.5
        band = _mask_boundary_band(m, radius=radius).to(device=device, dtype=torch.float32)
        ones = torch.ones((H, W), device=device, dtype=torch.float32)
        return torch.stack([band, ones], dim=-1)

    acc = accumulate(gs, cams, _g_fn, D=2, downscale=downscale, chunk_D=2)
    W_edge = acc[:, 0]
    W_tot = acc[:, 1]
    return (W_tot >= min_weight) & ((W_edge / W_tot.clamp_min(1e-8)) > 0.5)


def floater_subset(
    gs: GaussianModel,
    scene: Scene,
    cams: list[Camera] | None = None,
    downscale: int = 2,
    min_weight: float = 1e-3,
    low_weight_quantile: float = 0.20,
    depth_rel_thresh: float = 0.05,
) -> Tensor:
    """Identify floater Gaussians (bottom 20% visible W_i AND >5% relative depth deviation).

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        scene: Target :class:`Scene`.
        cams: Cameras to evaluate over; defaults to training cameras.
        downscale: Spatial downscale factor.
        min_weight: Minimum total weight ``W_i`` for visibility.
        low_weight_quantile: Quantile among visible Gaussians (default 0.20).
        depth_rel_thresh: Relative depth deviation threshold (default 0.05).

    Returns:
        Boolean tensor ``[N]`` on ``gs.device``.
    """
    if cams is None:
        cams = scene.cameras_by_split("train")
    device = gs.device
    N = gs.num_gaussians

    W_total = torch.zeros((N,), device=device, dtype=torch.float32)
    weighted_dev_sum = torch.zeros((N,), device=device, dtype=torch.float32)

    for cam in cams:
        with torch.no_grad():
            out = rasterize(gs, cam, colors=None, downscale=downscale, render_depth=True)
            assert out.depth is not None
            depth_map = out.depth[..., 0]  # [H, W]
            ones_map = torch.ones_like(depth_map)
            g_map = torch.stack([depth_map, ones_map], dim=-1)  # [H, W, 2]

        acc_c = accumulate(gs, [cam], lambda _c, gm=g_map: gm, D=2, downscale=downscale, chunk_D=2)
        WD_c = acc_c[:, 0]
        W_c = acc_c[:, 1]

        with torch.no_grad():
            R_c = cam.viewmat[:3, :3].to(device=device, dtype=torch.float32)
            t_c = cam.viewmat[:3, 3].to(device=device, dtype=torch.float32)
            z_c = (gs.means @ R_c.T + t_c[None])[:, 2]
            d_bar_c = WD_c / W_c.clamp_min(1e-8)
            rel_dev_c = (z_c - d_bar_c).abs() / d_bar_c.abs().clamp_min(1e-4)
            mask_c = W_c > 1e-8
            W_total[mask_c] += W_c[mask_c]
            weighted_dev_sum[mask_c] += W_c[mask_c] * rel_dev_c[mask_c]

    visible = W_total > float(min_weight)
    if not visible.any():
        return torch.zeros((N,), device=device, dtype=torch.bool)

    w_thresh = torch.quantile(W_total[visible], float(low_weight_quantile))
    low_weight = visible & (W_total <= w_thresh)
    mean_rel_dev = weighted_dev_sum / W_total.clamp_min(1e-8)
    return low_weight & (mean_rel_dev > float(depth_rel_thresh))
