"""Placeholder adapter for ScanNet++ (optional; requires restricted dataset access)."""

from __future__ import annotations

from ifseg.data.base import Scene


def list_scenes() -> list[str]:
    """Return available ScanNet++ scenes (empty when dataset is not configured)."""
    return []


def load_scannetpp_scene(scene_name: str, **_kwargs) -> Scene:
    """Load a ScanNet++ scene (not yet enabled on this server)."""
    raise NotImplementedError(
        "ScanNet++ dataset is optional and currently disabled in configs/data.yaml."
    )
