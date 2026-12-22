"""ScanNet MCMC 3DGS dataset loader and SceneSplat attribute preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

DEFAULT_SCANNET_3DGS_ROOT = Path("/data/datasets/3dgs_dataset/base_3dgs/scannet_mcmc_3dgs_lang_base")
SH_C0 = 0.28209479177387814


def list_scannet_3dgs_scenes(
    split: str = "train",
    root: str | Path = DEFAULT_SCANNET_3DGS_ROOT,
) -> list[str]:
    """Return sorted scene names under ``<root>/<split>``."""
    sdir = Path(root) / split
    if not sdir.is_dir():
        return []
    return sorted(p.name for p in sdir.iterdir() if p.is_dir())


def compute_gaussian_quality(opacity: Tensor, scale: Tensor) -> Tensor:
    """Compute per-Gaussian quality descriptor ``[N, 5]``: opacity, log-scale(3), anisotropy."""
    op = opacity.reshape(-1, 1).clamp(0.0, 1.0)
    sc = scale.clamp_min(1e-5)
    log_sc = torch.log(sc)
    aniso = torch.log(sc.max(dim=-1, keepdim=True).values / sc.min(dim=-1, keepdim=True).values.clamp_min(1e-5))
    return torch.cat([op, log_sc, aniso.clamp(0.0, 6.0)], dim=-1)


def load_scannet_3dgs_scene(
    scene_name: str,
    split: str = "train",
    root: str | Path = DEFAULT_SCANNET_3DGS_ROOT,
    min_instance_gs: int = 200,
) -> dict[str, Any]:
    """Load one ScanNet MCMC 3DGS scene into SceneSplat-compatible float32 tensors (CPU)."""
    sdir = Path(root) / split / scene_name
    if not sdir.is_dir():
        raise FileNotFoundError(f"ScanNet 3DGS scene not found: {sdir}")

    coord = torch.from_numpy(np.load(sdir / "coord.npy").astype(np.float32))
    color_u8 = np.load(sdir / "color.npy").astype(np.float32)
    color = torch.from_numpy(color_u8 / 127.5 - 1.0)  # NormalizeColor -> [-1, 1]
    opacity = torch.from_numpy(np.load(sdir / "opacity.npy").astype(np.float32)).reshape(-1, 1)
    quat = torch.from_numpy(np.load(sdir / "quat.npy").astype(np.float32))
    scale = torch.from_numpy(np.load(sdir / "scale.npy").astype(np.float32))

    out: dict[str, Any] = {
        "scene": scene_name,
        "split": split,
        "coord": coord,
        "color": color,
        "opacity": opacity,
        "quat": quat,
        "scale": scale,
        "quality": compute_gaussian_quality(opacity, scale),
    }

    inst_path = sdir / "instance.npy"
    if inst_path.exists():
        inst_np = np.load(inst_path).astype(np.int32)
        u, c = np.unique(inst_np, return_counts=True)
        valid_ids = [int(i) for i, cnt in zip(u, c) if i >= 0 and cnt >= min_instance_gs]
        out["instance"] = torch.from_numpy(inst_np)
        out["valid_instances"] = valid_ids
    else:
        out["instance"] = None
        out["valid_instances"] = []

    return out


def gaussian_model_to_scenesplat_dict(gs, scene_name: str = "custom") -> dict[str, Any]:
    """Convert :class:`ifseg.gs.model.GaussianModel` to SceneSplat-compatible dict (CPU float32)."""
    coord = gs.means.detach().cpu().to(torch.float32)
    # DC SH0 -> RGB in [0, 1] -> NormalizeColor in [-1, 1]
    rgb = (gs.sh[:, 0, :].detach().cpu().to(torch.float32) * SH_C0 + 0.5).clamp(0.0, 1.0)
    color = rgb * 2.0 - 1.0
    opacity = gs.opacities.detach().cpu().to(torch.float32).reshape(-1, 1).clamp(0.0, 1.0)
    quat = gs.quats.detach().cpu().to(torch.float32)
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = gs.scales.detach().cpu().to(torch.float32).clamp_min(1e-5)

    return {
        "scene": scene_name,
        "split": "zero_shot",
        "coord": coord,
        "color": color,
        "opacity": opacity,
        "quat": quat,
        "scale": scale,
        "quality": compute_gaussian_quality(opacity, scale),
        "instance": None,
        "valid_instances": [],
    }


def voxelize_3dgs(
    coord: Tensor,
    grid_size: float = 0.02,
    max_voxels: int = 300_000,
    opacity: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Voxelize 3D Gaussian centers into unique integer grid coordinates.

    When ``opacity`` is provided, picks the highest-opacity Gaussian as each voxel's representative.
    Returns:
        ``(unique_idx [M], grid_coord [M, 3] int32, inverse [N] int64)``.
    """
    c_np = coord.detach().cpu().numpy().astype(np.float64)
    if opacity is not None:
        order = np.argsort(-opacity.detach().cpu().numpy().reshape(-1))
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(order.shape[0])
        c_ord = c_np[order]
    else:
        order = None
        inv_order = None
        c_ord = c_np

    c_min = c_ord.min(axis=0, keepdims=True)
    # Adapt grid_size slightly if scene is huge (e.g., outdoor SPIn-NeRF) so voxel count stays bounded
    gs = float(grid_size)
    for _ in range(5):
        gc = np.floor((c_ord - c_min) / gs).astype(np.int64)
        # Pack 3D grid coords into unique keys via structured view
        gc_contig = np.ascontiguousarray(gc)
        row_view = gc_contig.view(np.dtype((np.void, gc_contig.dtype.itemsize * 3))).ravel()
        _, u_ord, inv_ord = np.unique(row_view, return_index=True, return_inverse=True)
        if u_ord.shape[0] <= max_voxels:
            break
        gs *= 1.5

    grid_coord = gc[u_ord].astype(np.int32)
    if order is not None and inv_order is not None:
        unique_idx = order[u_ord]
        inverse = inv_ord[inv_order]
    else:
        unique_idx = u_ord
        inverse = inv_ord
    return (
        torch.from_numpy(unique_idx.astype(np.int64)),
        torch.from_numpy(grid_coord),
        torch.from_numpy(inverse.astype(np.int64)),
    )
