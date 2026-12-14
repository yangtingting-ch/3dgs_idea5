"""Dataset adapters producing unified Scene objects."""

from __future__ import annotations

from ifseg.data.base import Camera, ObjectGT, Scene, default_gs_path
from ifseg.data.lerf_mask import list_scenes as list_lerf_mask_scenes
from ifseg.data.lerf_mask import load_lerf_mask_scene
from ifseg.data.nvos import list_scenes as list_nvos_scenes
from ifseg.data.nvos import load_nvos_scene
from ifseg.data.spinnerf import list_scenes as list_spinnerf_scenes
from ifseg.data.spinnerf import load_spinnerf_scene

__all__ = [
    "Camera",
    "ObjectGT",
    "Scene",
    "default_gs_path",
    "list_scenes",
    "load_scene",
]


def list_scenes(dataset: str) -> list[str]:
    """List scene names for a given dataset key."""
    if dataset == "spinnerf":
        return list_spinnerf_scenes()
    if dataset == "nvos":
        return list_nvos_scenes()
    if dataset == "lerf_mask":
        return list_lerf_mask_scenes()
    raise ValueError(f"Unknown or disabled dataset: {dataset}")


def load_scene(dataset: str, scene_name: str, **kwargs) -> Scene:
    """Load a scene by ``dataset`` and ``scene_name``."""
    if dataset == "spinnerf":
        return load_spinnerf_scene(scene_name, **kwargs)
    if dataset == "nvos":
        return load_nvos_scene(scene_name, **kwargs)
    if dataset == "lerf_mask":
        return load_lerf_mask_scene(scene_name, **kwargs)
    raise ValueError(f"Unknown or disabled dataset: {dataset}")
