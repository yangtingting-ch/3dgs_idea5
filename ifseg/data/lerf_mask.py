"""Dataset adapter for LERF-Mask (figurines, ramen, teatime)."""

from __future__ import annotations

from pathlib import Path

from ifseg.config import load_data_config
from ifseg.data.base import ObjectGT, Scene, default_gs_path, load_binary_mask, load_colmap_cameras


def _resolve_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root)
    cfg = load_data_config()
    return Path(cfg["lerf_mask"]["root"])


def list_scenes(root: str | Path | None = None) -> list[str]:
    """List available LERF-Mask scenes."""
    base = _resolve_root(root)
    return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "sparse" / "0").is_dir())


def load_lerf_mask_scene(
    scene_name: str,
    root: str | Path | None = None,
    gs_path: str | None = None,
) -> Scene:
    """Load a LERF-Mask scene into the unified :class:`Scene` structure."""
    scene_dir = _resolve_root(root) / scene_name
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"LERF-Mask scene directory not found: {scene_dir}")

    train_dir = scene_dir / "images_train"
    train_names = {p.name for p in train_dir.iterdir() if p.is_file()} if train_dir.is_dir() else set()

    def _split_fn(idx: int, name: str) -> str:
        if name.startswith("test_"):
            return "test"
        if train_names:
            return "train" if name in train_names else "test"
        return "test" if idx % 8 == 0 else "train"

    cameras = load_colmap_cameras(
        sparse_dir=scene_dir / "sparse" / "0",
        images_dir=scene_dir / "images",
        split_fn=_split_fn,
    )
    cam_by_name = {c.name: c for c in cameras}

    obj_masks: dict[str, dict[str, object]] = {}
    test_mask_root = scene_dir / "test_mask"
    if test_mask_root.is_dir():
        for view_dir in sorted(test_mask_root.iterdir()):
            if not view_dir.is_dir():
                continue
            # Match test_<idx>.<ext>
            matching_cam = None
            for cam in cameras:
                if Path(cam.name).stem == f"test_{view_dir.name}":
                    matching_cam = cam
                    break
            if matching_cam is None or matching_cam.name not in cam_by_name:
                continue
            for mask_file in sorted(view_dir.glob("*.png")):
                obj_id = mask_file.stem
                mask = load_binary_mask(
                    mask_file,
                    target_hw=(matching_cam.height, matching_cam.width),
                )
                obj_masks.setdefault(obj_id, {})[matching_cam.name] = mask

    objects = [
        ObjectGT(object_id=obj_id, masks=masks)
        for obj_id, masks in sorted(obj_masks.items())
    ]

    return Scene(
        name=scene_name,
        dataset="lerf_mask",
        cameras=cameras,
        objects=objects,
        gs_path=gs_path if gs_path is not None else default_gs_path("lerf_mask", scene_name),
    )
