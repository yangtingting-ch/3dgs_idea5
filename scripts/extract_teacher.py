"""CLI to extract and cache SAM2 64x64 fp16 PCA features and k-means prototypes."""

from __future__ import annotations

import argparse
import time

from ifseg.config import Config, load_config
from ifseg.data import list_scenes, load_scene
from ifseg.teacher.prototypes import fit_prototypes
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def run_scene(dataset: str, scene_name: str, cfg: Config, force: bool = False) -> None:
    scene = load_scene(dataset, scene_name)
    out_dir = str(default_teacher_dir(scene.dataset, scene.name))
    t0 = time.perf_counter()
    extract_and_cache(
        scene,
        out_dir=out_dir,
        pca_dim=cfg.teacher.pca_dim,
        seed=cfg.seed,
        force=force,
    )
    t_feat = time.perf_counter() - t0
    t1 = time.perf_counter()
    protos = fit_prototypes(
        scene,
        M=cfg.proto.M,
        n_samples=cfg.proto.n_samples,
        seed=cfg.seed,
        out_dir=out_dir,
    )
    t_proto = time.perf_counter() - t1
    print(
        f"[TEACHER] {dataset}/{scene_name}: cached {len(scene.cameras_by_split('train'))} views "
        f"({t_feat:.2f}s), protos {tuple(protos.shape)} ({t_proto:.2f}s) -> {out_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SAM2 teacher features and fit prototypes.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default="spinnerf", choices=["spinnerf", "nvos", "lerf_mask", "all"])
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    datasets = ["spinnerf", "nvos", "lerf_mask"] if args.dataset == "all" else [args.dataset]

    if args.all or args.dataset == "all":
        for ds in datasets:
            seen = set()
            for s in list_scenes(ds):
                base = "horns" if (ds == "nvos" and s.startswith("horns")) else s
                if base in seen:
                    continue
                seen.add(base)
                run_scene(ds, s, cfg, force=args.force)
    else:
        if not args.scene:
            raise SystemExit("Specify --scene or --all")
        run_scene(args.dataset, args.scene, cfg, force=args.force)


if __name__ == "__main__":
    main()
