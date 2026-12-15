"""CLI to lift 2D teacher features/assignments onto 3D Gaussians."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

from ifseg.config import load_config
from ifseg.data import load_scene
from ifseg.gs.model import GaussianModel
from ifseg.lift.ludvig import lift_ludvig_features, lift_ludvig_pi
from ifseg.teacher.prototypes import fit_prototypes
from ifseg.teacher.sam2_features import default_teacher_dir, extract_and_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Lift 2D teacher features to 3DGS.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--method", type=str, required=True, choices=["ludvig"])
    parser.add_argument("--dataset", type=str, default="spinnerf")
    parser.add_argument("--scene", type=str, required=True)
    parser.add_argument("--downscale", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--with_continuous", action="store_true", help="Also lift 64-D continuous features for LUDVIG.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    scene = load_scene(args.dataset, args.scene)
    gs = GaussianModel.load(scene.gs_path, device="cuda")

    downscale = args.downscale if args.downscale is not None else cfg.em.downscale
    # Ensure 4K LLFF images stay aligned with training resolution
    if scene.cameras[0].width > 2000 and downscale < 4:
        downscale = max(downscale, 4)

    teacher_dir = str(default_teacher_dir(scene.dataset, scene.name))
    extract_and_cache(scene, out_dir=teacher_dir, pca_dim=cfg.teacher.pca_dim, seed=cfg.seed)
    protos = fit_prototypes(scene, M=cfg.proto.M, n_samples=cfg.proto.n_samples, seed=cfg.seed, out_dir=teacher_dir)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if args.method == "ludvig":
        q = lift_ludvig_pi(
            gs,
            scene,
            protos,
            beta=cfg.proto.beta,
            downscale=downscale,
            teacher_dir=teacher_dir,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        payload = {
            "method": "ludvig",
            "dataset": scene.dataset,
            "scene": scene.name,
            "q": q.detach().cpu(),
            "protos": protos.cpu(),
            "beta": cfg.proto.beta,
            "M": cfg.proto.M,
            "downscale": downscale,
            "seconds": seconds,
            "gpu": torch.cuda.get_device_name(0),
        }
        if args.with_continuous:
            t_c0 = time.perf_counter()
            f_cont = lift_ludvig_features(
                gs,
                scene,
                pca_dim=cfg.teacher.pca_dim,
                downscale=downscale,
                teacher_dir=teacher_dir,
            )
            torch.cuda.synchronize()
            payload["f_cont"] = f_cont.detach().cpu()
            payload["continuous_seconds"] = time.perf_counter() - t_c0
    else:
        raise ValueError(f"Unsupported method: {args.method}")

    if args.out is None:
        base = "horns" if (scene.dataset == "nvos" and scene.name.startswith("horns")) else scene.name
        out_path = Path(os.environ["IFSEG_CACHE"]) / "lift" / scene.dataset / base / f"{args.method}.pt"
    else:
        out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[LIFT] {args.method} on {scene.dataset}/{scene.name}: q={tuple(q.shape)}, time={seconds:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
