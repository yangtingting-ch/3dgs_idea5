"""Pre-cache frozen SceneSplat PTv3 voxel features for ScanNet 3DGS train/val scenes."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

from ifseg.feedforward.backbone import SceneSplatBackbone
from ifseg.feedforward.dataset import list_scannet_3dgs_scenes, load_scannet_3dgs_scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--grid-size", type=float, default=0.02)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--max-scenes", type=int, default=0)
    args = parser.parse_args()

    out_root = Path(
        args.out_root
        or Path(os.environ.get("IFSEG_CACHE", "/data/ytt/idea5_cache")) / "scenesplat_feats"
    )
    backbone = SceneSplatBackbone(grid_size=args.grid_size, device="cuda")

    for sp in args.splits:
        scenes = list_scannet_3dgs_scenes(sp)
        if args.max_scenes > 0:
            scenes = scenes[: args.max_scenes]
        sp_dir = out_root / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Caching SceneSplat features for split={sp} ({len(scenes)} scenes) ===")
        for idx, s_name in enumerate(scenes, 1):
            dst = sp_dir / f"{s_name}.pt"
            if dst.exists():
                continue
            t0 = time.perf_counter()
            gs_dict = load_scannet_3dgs_scene(s_name, split=sp)
            enc = backbone.encode_scene(gs_dict)
            enc["scene"] = s_name
            enc["split"] = sp
            enc["valid_instances"] = gs_dict["valid_instances"]
            torch.save(enc, dst)
            dt = time.perf_counter() - t0
            print(
                f"[{idx:02d}/{len(scenes):02d}] {sp}/{s_name}: "
                f"N={gs_dict['coord'].shape[0]:,} -> M={enc['voxel_coord'].shape[0]:,} voxels, "
                f"insts={len(gs_dict['valid_instances'])}, {dt:.2f}s"
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
