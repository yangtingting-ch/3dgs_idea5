"""Core data structures and shared COLMAP/image utilities for scene adapters."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor


@dataclass
class Camera:
    """Single calibrated camera view."""

    name: str
    K: Tensor          # [3, 3] float32
    viewmat: Tensor    # [4, 4] world->camera, float32
    width: int
    height: int
    image_path: str
    split: str         # "train" | "test"


@dataclass
class ObjectGT:
    """Ground-truth binary masks for one annotated object across views."""

    object_id: str
    masks: dict[str, Tensor]   # camera.name -> [H, W] bool


@dataclass
class Scene:
    """Unified representation of a 3DGS scene with cameras and object masks."""

    name: str
    dataset: str
    cameras: list[Camera]
    objects: list[ObjectGT]
    gs_path: str

    def cameras_by_split(self, split: str) -> list[Camera]:
        """Return all cameras belonging to ``split`` (``'train'`` or ``'test'``)."""
        return [c for c in self.cameras if c.split == split]

    def camera_map(self) -> dict[str, Camera]:
        """Return a mapping from ``camera.name`` to :class:`Camera`."""
        return {c.name: c for c in self.cameras}


def default_gs_path(dataset: str, scene_name: str) -> str:
    """Return the canonical 3DGS checkpoint/ply path under ``$IFSEG_CACHE/gs``."""
    cache_root = Path(os.environ.get("IFSEG_CACHE", ""))
    if not str(cache_root):
        return ""
    scene_dir = cache_root / "gs" / dataset / scene_name
    for candidate in (
        scene_dir / "point_cloud.ply",
        scene_dir / "ply" / "point_cloud_29999.ply",
        scene_dir / "ckpts" / "ckpt_29999_rank0.pt",
        scene_dir / "ckpts" / "ckpt_29999.pt",
    ):
        if candidate.exists():
            return str(candidate)
    # Search for any .ply or .pt inside scene_dir if present
    if scene_dir.exists():
        plys = sorted(scene_dir.rglob("*.ply"))
        if plys:
            return str(plys[-1])
        pts = sorted(scene_dir.rglob("*.pt"))
        if pts:
            return str(pts[-1])
    return str(scene_dir / "ckpts" / "ckpt_29999_rank0.pt")


def load_binary_mask(path: str | Path, target_hw: tuple[int, int] | None = None) -> Tensor:
    """Load an image mask as a ``[H, W]`` bool tensor.

    Non-zero pixels (threshold > 0 for binary/grayscale, or max channel > 0) are True.
    If ``target_hw`` ``(H, W)`` is provided and differs, resizes with nearest neighbor.
    """
    with Image.open(path) as img:
        if target_hw is not None and (img.height, img.width) != target_hw:
            img = img.resize((target_hw[1], target_hw[0]), resample=Image.NEAREST)
        arr = np.asarray(img)
    if arr.ndim == 3:
        mask = arr[..., :3].max(axis=-1) > 0
    else:
        mask = arr > 0
    return torch.from_numpy(mask.astype(np.bool_))


def _qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion ``[qw, qx, qy, qz]`` to a ``[3, 3]`` rotation matrix."""
    qw, qx, qy, qz = qvec
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float32,
    )


def _intrinsics_from_colmap(model_name: str, width: int, height: int, params: Sequence[float]) -> np.ndarray:
    """Construct ``[3, 3]`` pinhole intrinsics matrix ``K`` from COLMAP camera parameters."""
    if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
    elif model_name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
        fx, fy = float(params[0]), float(params[1])
        cx, cy = float(params[2]), float(params[3])
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model_name}")
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


_COLMAP_MODEL_IDS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}


def _read_next_bytes(fid, num_bytes: int, fmt: str) -> tuple:
    data = fid.read(num_bytes)
    return struct.unpack("<" + fmt, data)


def read_colmap_cameras(sparse_dir: Path) -> dict[int, tuple[np.ndarray, int, int]]:
    """Read COLMAP ``cameras.bin`` or ``cameras.txt`` -> ``cam_id -> (K [3,3], W, H)``."""
    bin_path = sparse_dir / "cameras.bin"
    txt_path = sparse_dir / "cameras.txt"
    cams: dict[int, tuple[np.ndarray, int, int]] = {}
    if bin_path.exists():
        with open(bin_path, "rb") as f:
            num_cams = _read_next_bytes(f, 8, "Q")[0]
            for _ in range(num_cams):
                cam_id, model_id, width, height = _read_next_bytes(f, 24, "iiQQ")
                model_name, num_params = _COLMAP_MODEL_IDS[model_id]
                params = _read_next_bytes(f, 8 * num_params, "d" * num_params)
                K = _intrinsics_from_colmap(model_name, int(width), int(height), params)
                cams[int(cam_id)] = (K, int(width), int(height))
        return cams
    if txt_path.exists():
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                cam_id = int(parts[0])
                model_name = parts[1]
                width, height = int(parts[2]), int(parts[3])
                params = [float(x) for x in parts[4:]]
                K = _intrinsics_from_colmap(model_name, width, height, params)
                cams[cam_id] = (K, width, height)
        return cams
    raise FileNotFoundError(f"Neither cameras.bin nor cameras.txt found in {sparse_dir}")


def read_colmap_images(sparse_dir: Path) -> list[tuple[str, int, np.ndarray]]:
    """Read COLMAP ``images.bin`` or ``images.txt`` -> list of ``(image_name, cam_id, viewmat [4,4])``."""
    bin_path = sparse_dir / "images.bin"
    txt_path = sparse_dir / "images.txt"
    entries: list[tuple[str, int, np.ndarray]] = []
    if bin_path.exists():
        with open(bin_path, "rb") as f:
            num_imgs = _read_next_bytes(f, 8, "Q")[0]
            for _ in range(num_imgs):
                props = _read_next_bytes(f, 64, "idddddddi")
                qvec = np.array(props[1:5], dtype=np.float64)
                tvec = np.array(props[5:8], dtype=np.float64)
                cam_id = int(props[8])
                name_chars = []
                while True:
                    ch = f.read(1)
                    if ch == b"\x00" or ch == b"":
                        break
                    name_chars.append(ch)
                img_name = b"".join(name_chars).decode("utf-8")
                num_pts2d = _read_next_bytes(f, 8, "Q")[0]
                f.seek(24 * num_pts2d, os.SEEK_CUR)
                R = _qvec_to_rotmat(qvec)
                viewmat = np.eye(4, dtype=np.float32)
                viewmat[:3, :3] = R
                viewmat[:3, 3] = tvec.astype(np.float32)
                entries.append((img_name, cam_id, viewmat))
        entries.sort(key=lambda x: x[0])
        return entries
    if txt_path.exists():
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        for i in range(0, len(lines), 2):
            parts = lines[i].split()
            qvec = np.array([float(x) for x in parts[1:5]], dtype=np.float64)
            tvec = np.array([float(x) for x in parts[5:8]], dtype=np.float64)
            cam_id = int(parts[8])
            img_name = " ".join(parts[9:])
            R = _qvec_to_rotmat(qvec)
            viewmat = np.eye(4, dtype=np.float32)
            viewmat[:3, :3] = R
            viewmat[:3, 3] = tvec.astype(np.float32)
            entries.append((img_name, cam_id, viewmat))
        entries.sort(key=lambda x: x[0])
        return entries
    raise FileNotFoundError(f"Neither images.bin nor images.txt found in {sparse_dir}")


def load_colmap_cameras(
    sparse_dir: Path,
    images_dir: Path,
    split_fn,
) -> list[Camera]:
    """Load COLMAP extrinsics/intrinsics paired with image files on disk.

    Args:
        sparse_dir: Directory containing ``cameras.{bin,txt}`` and ``images.{bin,txt}``.
        images_dir: Directory containing rendered/captured RGB images.
        split_fn: Callable ``(index: int, name: str) -> str`` returning ``"train"`` or ``"test"``.
    """
    cam_models = read_colmap_cameras(sparse_dir)
    img_entries = read_colmap_images(sparse_dir)

    # Index images on disk by exact relative name and by basename/stem fallback
    disk_images = {p.name: p for p in sorted(images_dir.iterdir()) if p.is_file()}
    disk_by_stem = {p.stem: p for p in disk_images.values()}

    cameras: list[Camera] = []
    for idx, (img_name, cam_id, viewmat_np) in enumerate(img_entries):
        base_name = Path(img_name).name
        img_path = disk_images.get(base_name) or disk_by_stem.get(Path(base_name).stem)
        if img_path is None:
            continue
        K_np, col_w, col_h = cam_models[cam_id]
        with Image.open(img_path) as im:
            actual_w, actual_h = im.size
        if (actual_w, actual_h) != (col_w, col_h):
            sx = actual_w / float(col_w)
            sy = actual_h / float(col_h)
            K_scaled = K_np.copy()
            K_scaled[0, 0] *= sx
            K_scaled[0, 2] *= sx
            K_scaled[1, 1] *= sy
            K_scaled[1, 2] *= sy
        else:
            K_scaled = K_np

        cameras.append(
            Camera(
                name=img_path.name,
                K=torch.from_numpy(K_scaled.astype(np.float32)),
                viewmat=torch.from_numpy(viewmat_np.astype(np.float32)),
                width=int(actual_w),
                height=int(actual_h),
                image_path=str(img_path),
                split=split_fn(idx, img_path.name),
            )
        )
    return cameras
