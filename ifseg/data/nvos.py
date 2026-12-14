"""Dataset adapter for NVOS (LLFF scenes with reference scribbles and target mask)."""

from __future__ import annotations

from pathlib import Path

from ifseg.config import load_data_config
from ifseg.data.base import ObjectGT, Scene, default_gs_path, load_binary_mask, load_colmap_cameras

NVOS_SCENES = [
    "fern",
    "flower",
    "fortress",
    "horns_center",
    "horns_left",
    "leaves",
    "orchids",
    "trex",
]


def _base_llff_name(scene_name: str) -> str:
    if scene_name.startswith("horns"):
        return "horns"
    return scene_name


def _resolve_roots(
    root: str | Path | None = None,
    llff_root: str | Path | None = None,
) -> tuple[Path, Path]:
    if root is not None and llff_root is not None:
        return Path(root), Path(llff_root)
    cfg = load_data_config()["nvos"]
    return (
        Path(root) if root is not None else Path(cfg["root"]),
        Path(llff_root) if llff_root is not None else Path(cfg["llff_root"]),
    )


def list_scenes(root: str | Path | None = None) -> list[str]:
    """List available NVOS scenes."""
    nvos_root, _ = _resolve_roots(root, root)
    masks_dir = nvos_root / "masks"
    if not masks_dir.is_dir():
        return list(NVOS_SCENES)
    return sorted(p.name for p in masks_dir.iterdir() if p.is_dir())


def load_nvos_scene(
    scene_name: str,
    root: str | Path | None = None,
    llff_root: str | Path | None = None,
    gs_path: str | None = None,
) -> Scene:
    """Load an NVOS scene into the unified :class:`Scene` structure.

    All COLMAP views except the GT target mask view are marked ``'train'``;
    the GT target mask view is marked ``'test'``.
    """
    nvos_root, llff_base = _resolve_roots(root, llff_root)
    base_scene = _base_llff_name(scene_name)
    colmap_scene_dir = llff_base / base_scene
    if not colmap_scene_dir.is_dir():
        raise FileNotFoundError(f"NVOS LLFF scene directory not found: {colmap_scene_dir}")

    mask_dir = nvos_root / "masks" / scene_name
    mask_files = sorted(mask_dir.glob("*_mask.png"))
    if not mask_files:
        raise FileNotFoundError(f"No *_mask.png found in {mask_dir}")
    mask_path = mask_files[0]
    gt_stem = mask_path.name[: -len("_mask.png")]

    def _split_fn(_idx: int, name: str) -> str:
        return "test" if Path(name).stem == gt_stem else "train"

    cameras = load_colmap_cameras(
        sparse_dir=colmap_scene_dir / "sparse" / "0",
        images_dir=colmap_scene_dir / "images",
        split_fn=_split_fn,
    )

    test_cams = [c for c in cameras if c.split == "test"]
    if not test_cams:
        raise RuntimeError(f"GT view '{gt_stem}' not found among COLMAP cameras in {colmap_scene_dir}")
    gt_cam = test_cams[0]
    gt_mask = load_binary_mask(mask_path, target_hw=(gt_cam.height, gt_cam.width))

    objects = [ObjectGT(object_id=scene_name, masks={gt_cam.name: gt_mask})]
    # Note: 3DGS model is shared by base LLFF scene (e.g. horns for horns_center/horns_left)
    resolved_gs = gs_path if gs_path is not None else default_gs_path("nvos", base_scene)

    return Scene(
        name=scene_name,
        dataset="nvos",
        cameras=cameras,
        objects=objects,
        gs_path=resolved_gs,
    )
