"""Pre-cache SceneSplat PTv3 768-D voxel features for zero-shot F3 test scenes (runs in scenesplat env)."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ifseg.feedforward.backbone import DEFAULT_SCENESPLAT_CKPT, SceneSplatBackbone
from ifseg.feedforward.dataset import compute_gaussian_quality, gaussian_model_to_scenesplat_dict
from ifseg.gs.model import GaussianModel


def _collect_gs_scenes(splits_path: str | Path, split: str = "test") -> list[tuple[str, str]]:
    """Return deduplicated ``(dataset, gs_scene_name)`` pairs for ``split`` (``dev`` or ``test``)."""
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = yaml.safe_load(f)
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for ds in ("spinnerf", "lerf_mask", "nvos"):
        for name in splits[ds][split]:
            gs_name = "horns" if (ds == "nvos" and name.startswith("horns")) else name
            key = (ds, gs_name)
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


def _normalize_scene_scale(gs_dict: dict, target_diag: float = 4.0) -> tuple[dict, float, float]:
    """Scale arbitrary-unit COLMAP 3DGS coords & scales to ScanNet-like metric extent."""
    coord = gs_dict["coord"]
    op = gs_dict["opacity"].reshape(-1)
    core = coord[op > 0.1]
    if core.shape[0] < 1000:
        core = coord
    c_np = core.numpy()
    p10, p90 = np.percentile(c_np, [10, 90], axis=0)
    center = torch.from_numpy(np.median(c_np, axis=0).astype(np.float32)).reshape(1, 3)
    raw_diag = float(np.linalg.norm(p90 - p10))
    scale_factor = float(target_diag / max(raw_diag, 1e-3))

    out = dict(gs_dict)
    # Clamp extreme sky/infinity outlier Gaussians (>50m from 4m foreground center) so PTv3
    # serialization depth stays well below the 63-bit integer limit.
    out["coord"] = ((coord - center) * scale_factor).clamp(-50.0, 50.0)
    out["scale"] = (gs_dict["scale"] * scale_factor).clamp(1e-5, 5.0)
    out["quality"] = compute_gaussian_quality(out["opacity"], out["scale"])
    return out, raw_diag, scale_factor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--split", default="test", choices=("dev", "test"))
    parser.add_argument("--gs-cache", default=None, help="Root of trained 3DGS checkpoints ($IFSEG_CACHE/gs)")
    parser.add_argument("--out-dir", default=None, help="Output cache dir ($IFSEG_CACHE/scenesplat_zeroshot)")
    parser.add_argument("--ckpt", default=str(DEFAULT_SCENESPLAT_CKPT))
    parser.add_argument("--grid-size", type=float, default=0.02)
    parser.add_argument("--max-voxels", type=int, default=300_000)
    parser.add_argument("--target-diag", type=float, default=4.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cache_root = Path(os.environ.get("IFSEG_CACHE", "/data/ytt/idea5_cache"))
    gs_root = Path(args.gs_cache) if args.gs_cache else (cache_root / "gs")
    out_root = Path(args.out_dir) if args.out_dir else (cache_root / "scenesplat_zeroshot")
    out_root.mkdir(parents=True, exist_ok=True)

    scenes = _collect_gs_scenes(args.splits, split=args.split)
    print(f"Target zero-shot {args.split} 3DGS scenes: {len(scenes)}")

    backbone = SceneSplatBackbone(ckpt_path=args.ckpt, grid_size=args.grid_size, device="cuda")
    t_start = time.perf_counter()

    for idx, (ds, sc) in enumerate(scenes, 1):
        out_p = out_root / ds / f"{sc}.pt"
        if out_p.exists() and not args.overwrite:
            print(f"[{idx:02d}/{len(scenes)}] SKIP {ds}/{sc} (cached)")
            continue
        ckpt_p = gs_root / ds / sc / "ckpts" / "ckpt_29999.pt"
        if not ckpt_p.exists():
            ckpt_p = gs_root / ds / sc / "point_cloud.ply"
        t0 = time.perf_counter()
        gs = GaussianModel.load(ckpt_p, device="cpu")
        gs_dict = gaussian_model_to_scenesplat_dict(gs, scene_name=f"{ds}/{sc}")
        gs_norm, raw_diag, scale_factor = _normalize_scene_scale(gs_dict, target_diag=args.target_diag)
        enc = backbone.encode_scene(gs_norm, max_voxels=args.max_voxels)
        secs = time.perf_counter() - t0
        enc["scale_factor"] = scale_factor
        enc["raw_diag"] = raw_diag
        enc["seconds"] = secs

        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(enc, out_p)
        print(
            f"[{idx:02d}/{len(scenes)}] {ds}/{sc}: N={gs.num_gaussians} "
            f"raw_diag={raw_diag:.3f} sf={scale_factor:.3f} -> M={enc['voxel_coord'].shape[0]} ({secs:.2f}s)"
        )

    print(f"Done caching {len(scenes)} zero-shot test scenes in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
