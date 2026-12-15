"""SAM2 teacher feature extraction, PCA compression, and disk caching."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from ifseg.data.base import Camera, Scene

_SAM2_PREDICTOR = None


def _base_scene_name(scene: Scene) -> str:
    if scene.dataset == "nvos" and scene.name.startswith("horns"):
        return "horns"
    return scene.name


def default_teacher_dir(dataset: str, scene_name: str) -> Path:
    """Return canonical teacher feature cache directory under ``$IFSEG_CACHE/teacher``."""
    cache_root = Path(os.environ["IFSEG_CACHE"])
    base_name = "horns" if (dataset == "nvos" and scene_name.startswith("horns")) else scene_name
    return cache_root / "teacher" / dataset / base_name


def get_sam2_predictor(device: str = "cuda"):
    """Lazily construct and cache the ``SAM2ImagePredictor`` singleton."""
    global _SAM2_PREDICTOR
    if _SAM2_PREDICTOR is not None:
        return _SAM2_PREDICTOR

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cache_root = Path(os.environ["IFSEG_CACHE"])
    ckpt_path = cache_root / "checkpoints" / "sam2.1_hiera_large.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SAM2 checkpoint not found: {ckpt_path}")

    model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(ckpt_path), device=device)
    _SAM2_PREDICTOR = SAM2ImagePredictor(model)
    return _SAM2_PREDICTOR


def _encode_image_embed(image_path: str, device: str = "cuda") -> Tensor:
    """Run SAM2 image encoder and return ``[256, 64, 64]`` float32 on CPU."""
    predictor = get_sam2_predictor(device=device)
    with Image.open(image_path) as im:
        rgb = np.array(im.convert("RGB"), copy=True)
    with torch.inference_mode():
        predictor.set_image(rgb)
        embed = predictor._features["image_embed"][0].detach().float().cpu()  # [256, 64, 64]
    return embed


def extract_and_cache(
    scene: Scene,
    out_dir: str | None = None,
    pca_dim: int = 64,
    n_pca_samples: int = 200_000,
    seed: int = 0,
    force: bool = False,
) -> None:
    """Extract SAM2 ``image_embed`` for training views, fit PCA, and cache fp16 ``[64, 64, pca_dim]``.

    Args:
        scene: Target :class:`Scene`.
        out_dir: Destination cache directory; defaults to ``$IFSEG_CACHE/teacher/<dataset>/<scene>``.
        pca_dim: Target PCA dimensionality (default 64).
        n_pca_samples: Max spatial tokens sampled across train views to fit PCA.
        seed: Random seed for PCA token subsampling.
        force: Re-extract even if ``pca.pt`` and all train caches already exist.
    """
    cache_dir = Path(out_dir) if out_dir is not None else default_teacher_dir(scene.dataset, scene.name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pca_path = cache_dir / "pca.pt"

    train_cams = scene.cameras_by_split("train")
    if not force and pca_path.exists():
        if all((cache_dir / f"{Path(c.name).stem}.pt").exists() for c in train_cams):
            return

    embeds: list[Tensor] = []
    for cam in train_cams:
        embeds.append(_encode_image_embed(cam.image_path, device="cuda"))

    # Stack [T, 256, 64, 64] -> [T * 4096, 256]
    stacked = torch.stack(embeds, dim=0)  # [T, 256, 64, 64]
    flat = stacked.permute(0, 2, 3, 1).reshape(-1, stacked.shape[1])  # [M_tok, 256]

    gen = torch.Generator().manual_seed(seed)
    if flat.shape[0] > n_pca_samples:
        idx = torch.randperm(flat.shape[0], generator=gen)[:n_pca_samples]
        sample = flat[idx].cuda()
    else:
        sample = flat.cuda()

    mean = sample.mean(dim=0)  # [256]
    centered = sample - mean[None]
    # SVD on covariance or direct SVD of centered tokens
    _, _, vt = torch.linalg.svd(centered, full_matrices=False)
    components = vt[:pca_dim].T.contiguous()  # [256, pca_dim]

    torch.save(
        {
            "mean": mean.cpu().float(),
            "components": components.cpu().float(),
            "pca_dim": int(pca_dim),
        },
        pca_path,
    )

    mean_gpu = mean[None, None, :]
    for cam, emb in zip(train_cams, embeds):
        hwc = emb.permute(1, 2, 0).cuda()  # [64, 64, 256]
        proj = ((hwc - mean_gpu) @ components).to(dtype=torch.float16).cpu()  # [64, 64, pca_dim]
        torch.save(proj, cache_dir / f"{Path(cam.name).stem}.pt")


def load_features(
    scene: Scene,
    cam: Camera,
    size_hw: tuple[int, int],
    out_dir: str | None = None,
) -> Tensor:
    """Load cached 64x64 PCA teacher features and bilinearly upsample to ``size_hw``.

    If ``cam`` is not yet cached (e.g. an interactive test/click view), encodes it on
    the fly with SAM2 using the scene's fitted ``pca.pt`` and caches the fp16 result.

    Returns:
        Tensor of shape ``[H, W, pca_dim]``, dtype ``torch.float32`` on CPU.
    """
    cache_dir = Path(out_dir) if out_dir is not None else default_teacher_dir(scene.dataset, scene.name)
    feat_path = cache_dir / f"{Path(cam.name).stem}.pt"

    if feat_path.exists():
        low = torch.load(feat_path, map_location="cpu", weights_only=False)  # [64, 64, D] fp16
    else:
        pca_path = cache_dir / "pca.pt"
        if not pca_path.exists():
            raise FileNotFoundError(
                f"Teacher PCA parameters not found at {pca_path}. Run extract_and_cache() first."
            )
        pca = torch.load(pca_path, map_location="cpu", weights_only=False)
        emb = _encode_image_embed(cam.image_path, device="cuda")  # [256, 64, 64]
        hwc = emb.permute(1, 2, 0)
        low = ((hwc - pca["mean"][None, None, :]) @ pca["components"]).to(dtype=torch.float16)
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(low, feat_path)

    H, W = int(size_hw[0]), int(size_hw[1])
    up = F.interpolate(
        low.float().permute(2, 0, 1)[None],  # [1, D, 64, 64]
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )[0].permute(1, 2, 0).contiguous()  # [H, W, D]
    return up
