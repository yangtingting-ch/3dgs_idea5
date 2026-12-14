"""Placeholder adapter for Replica (currently disabled per user configuration)."""

from __future__ import annotations

from ifseg.data.base import Scene


def list_scenes() -> list[str]:
    """Return available Replica scenes (empty when dataset is not configured)."""
    return []


def load_replica_scene(scene_name: str, **_kwargs) -> Scene:
    """Load a Replica scene (not yet enabled on this server)."""
    raise NotImplementedError(
        "Replica dataset is not present on the server and is disabled in configs/data.yaml."
    )
