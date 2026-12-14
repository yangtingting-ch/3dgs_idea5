"""Dataset adapter for SPIn-NeRF."""

from __future__ import annotations

import gzip
import io
import zlib
from pathlib import Path

import torch
from PIL import Image

from ifseg.config import load_data_config
from ifseg.data.base import Camera, ObjectGT, Scene, default_gs_path


def _load_ptz(path: Path):
    """Load a ``.ptz`` file (zlib-compressed, gzip-compressed, or raw torch pickle)."""
    raw = path.read_bytes()
    for decompress in (zlib.decompress, gzip.decompress, lambda b: b):
        try:
            return torch.load(io.BytesIO(decompress(raw)), weights_only=False)
        except Exception:
            continue
    raise RuntimeError(f"Failed to decode .ptz file: {path}")


def _resolve_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root)
    cfg = load_data_config()
    return Path(cfg["spinnerf"]["root"])


def list_scenes(root: str | Path | None = None) -> list[str]:
    """List available SPIn-NeRF scene names."""
    base = _resolve_root(root)
    return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "scenes").is_dir())


def _read_split_stems(split_file: Path) -> set[str]:
    stems: set[str] = set()
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            stems.add(parts[-1])
    return stems


def load_spinnerf_scene(
    scene_name: str,
    root: str | Path | None = None,
    gs_path: str | None = None,
) -> Scene:
    """Load a SPIn-NeRF scene into the unified :class:`Scene` structure."""
    base = _resolve_root(root) / scene_name
    scene_dir = base / "scenes" / "scene_0"
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"SPIn-NeRF scene directory not found: {scene_dir}")

    train_stems = _read_split_stems(base / "splits" / "train.txt")
    valid_stems = _read_split_stems(base / "splits" / "valid.txt")

    rgb_dir = scene_dir / "rgb"
    cam_dir = scene_dir / "camera"
    inst_dir = scene_dir / "instances"

    cameras: list[Camera] = []
    obj_masks: dict[int, dict[str, torch.Tensor]] = {}

    for rgb_path in sorted(rgb_dir.iterdir()):
        if not rgb_path.is_file():
            continue
        stem = rgb_path.stem
        if stem in train_stems:
            split = "train"
        elif stem in valid_stems:
            split = "test"
        else:
            continue

        cam_data = _load_ptz(cam_dir / f"{stem}.ptz")
        R = cam_data["rotation"].to(dtype=torch.float32)
        t = cam_data["translation"].to(dtype=torch.float32)
        fx, fy, cx, cy = [float(x) for x in cam_data["intrinsics"].tolist()]
        meta_w, meta_h = [int(x) for x in cam_data["image_size"].tolist()]

        with Image.open(rgb_path) as im:
            actual_w, actual_h = im.size
        if (actual_w, actual_h) != (meta_w, meta_h):
            sx = actual_w / float(meta_w)
            sy = actual_h / float(meta_h)
            fx *= sx
            cx *= sx
            fy *= sy
            cy *= sy

        K = torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        viewmat = torch.eye(4, dtype=torch.float32)
        viewmat[:3, :3] = R
        viewmat[:3, 3] = t

        cam = Camera(
            name=rgb_path.name,
            K=K,
            viewmat=viewmat,
            width=int(actual_w),
            height=int(actual_h),
            image_path=str(rgb_path),
            split=split,
        )
        cameras.append(cam)

        inst_path = inst_dir / f"{stem}.ptz"
        if inst_path.exists():
            inst = _load_ptz(inst_path)
            if not isinstance(inst, torch.Tensor):
                inst = torch.as_tensor(inst)
            if inst.shape != (actual_h, actual_w):
                inst = torch.nn.functional.interpolate(
                    inst[None, None].float(),
                    size=(actual_h, actual_w),
                    mode="nearest",
                )[0, 0].long()
            for obj_id in inst.unique().tolist():
                if int(obj_id) <= 0:
                    continue
                obj_masks.setdefault(int(obj_id), {})[cam.name] = inst == int(obj_id)

    objects = [
        ObjectGT(object_id=str(obj_id), masks=masks)
        for obj_id, masks in sorted(obj_masks.items())
    ]

    return Scene(
        name=scene_name,
        dataset="spinnerf",
        cameras=cameras,
        objects=objects,
        gs_path=gs_path if gs_path is not None else default_gs_path("spinnerf", scene_name),
    )
