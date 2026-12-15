"""Python wrapper for JIT-compiled top-K Gaussian termination weight CUDA kernel."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from gsplat.cuda._wrapper import fully_fused_projection, isect_offset_encode, isect_tiles
from torch import Tensor
from torch.utils.cpp_extension import load

from ifseg.data.base import Camera
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import _scaled_camera_params


@dataclass
class TopKWeights:
    """Per-pixel top-K contributing Gaussians from classic alpha blending.

    Attributes:
        ids: Gaussian indices ``[H, W, K]`` int32 (``-1`` for empty slots).
        ws: Termination weights ``w_i(p) = alpha_i * T_i`` ``[H, W, K]`` float32.
        alpha: Total pixel opacity ``[H, W]`` float32.
    """

    ids: Tensor
    ws: Tensor
    alpha: Tensor


@lru_cache(maxsize=1)
def _get_ext():
    if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    cache_root = Path(os.environ.get("IFSEG_CACHE", "experiments/cache")) / "torch_ext"
    cache_root.mkdir(parents=True, exist_ok=True)
    cu_path = Path(__file__).with_name("topk_kernel.cu")
    return load(
        name="ifseg_topk_cuda",
        sources=[str(cu_path)],
        build_directory=str(cache_root),
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


@torch.no_grad()
def topk_weights(
    gs: GaussianModel,
    cam: Camera,
    K: int = 16,
    downscale: int = 1,
) -> TopKWeights:
    """Compute top-``K`` highest-weight Gaussians per pixel via custom CUDA rasterizer.

    Uses gsplat projection and tile intersection with ``classic`` blending so
    returned ``(ids, ws, alpha)`` match :func:`ifseg.gs.accumulate.ray_weights`.
    """
    if not (1 <= K <= 32):
        raise ValueError(f"K must be in [1, 32], got {K}.")

    device = gs.device
    viewmats, Ks, W, H = _scaled_camera_params(cam, downscale=downscale, device=device)

    (
        batch_ids,
        camera_ids,
        gaussian_ids,
        radii,
        means2d,
        depths,
        conics,
        _,
    ) = fully_fused_projection(
        means=gs.means,
        covars=None,
        quats=gs.quats,
        scales=gs.scales,
        viewmats=viewmats,
        Ks=Ks,
        width=W,
        height=H,
        eps2d=0.3,
        packed=True,
        near_plane=0.01,
        far_plane=1e10,
        radius_clip=0.0,
        sparse_grad=False,
        calc_compensations=False,
        opacities=gs.opacities,
    )

    if gaussian_ids.numel() == 0:
        return TopKWeights(
            ids=torch.full((H, W, K), -1, dtype=torch.int32, device=device),
            ws=torch.zeros((H, W, K), dtype=torch.float32, device=device),
            alpha=torch.zeros((H, W), dtype=torch.float32, device=device),
        )

    opacities_packed = gs.opacities[gaussian_ids].contiguous()
    image_ids = (batch_ids + camera_ids).to(dtype=torch.int64).contiguous()

    tile_size = 16
    tile_width = math.ceil(W / float(tile_size))
    tile_height = math.ceil(H / float(tile_size))
    _, isect_ids, flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        segmented=False,
        packed=True,
        n_images=1,
        image_ids=image_ids,
        gaussian_ids=gaussian_ids,
    )
    isect_offsets = (
        isect_offset_encode(isect_ids, 1, tile_width, tile_height)
        .reshape(tile_height, tile_width)
        .contiguous()
    )

    ext = _get_ext()
    out_ids, out_ws, out_alpha = ext.topk_weights_fwd(
        means2d.contiguous(),
        conics.contiguous(),
        opacities_packed,
        gaussian_ids.to(dtype=torch.int32).contiguous(),
        isect_offsets,
        flatten_ids.to(dtype=torch.int32).contiguous(),
        W,
        H,
        tile_size,
        K,
    )
    return TopKWeights(ids=out_ids, ws=out_ws, alpha=out_alpha)
