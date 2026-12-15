"""GPU k-means++ prototype clustering and pixel soft-assignment."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import Scene
from ifseg.teacher.sam2_features import default_teacher_dir


def kmeans_gpu(
    X: Tensor,
    K: int,
    n_iters: int = 25,
    seed: int = 0,
    normalize_centers: bool = True,
) -> Tensor:
    """Run k-means++ initialization followed by Lloyd iterations on GPU.

    Args:
        X: Data matrix ``[N, D]`` float32 (moved to CUDA if available).
        K: Number of clusters.
        n_iters: Maximum Lloyd iterations.
        seed: Random seed for k-means++ initialization.
        normalize_centers: If True, L2-normalize cluster centers after each step.

    Returns:
        Cluster centers ``[K, D]`` float32 on ``X``'s original device (or CUDA if ``X`` is CUDA).
    """
    orig_device = X.device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pts = X.to(device=device, dtype=torch.float32)
    N, D = pts.shape
    if N < K:
        raise ValueError(f"Number of samples ({N}) must be >= K ({K}).")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    # k-means++ initialization (chunked distance updates)
    centers = torch.empty((K, D), device=device, dtype=torch.float32)
    first_idx = int(torch.randint(0, N, (1,), generator=gen).item())
    centers[0] = pts[first_idx]

    min_d2 = torch.full((N,), float("inf"), device=device, dtype=torch.float32)
    chunk_sz = 65536
    for k in range(1, K):
        c_prev = centers[k - 1 : k]
        for s in range(0, N, chunk_sz):
            e = min(N, s + chunk_sz)
            d2 = ((pts[s:e] - c_prev) ** 2).sum(dim=-1)
            min_d2[s:e] = torch.minimum(min_d2[s:e], d2)
        probs = (min_d2 / min_d2.sum().clamp_min(1e-12)).cpu()
        next_idx = int(torch.multinomial(probs, 1, generator=gen).item())
        centers[k] = pts[next_idx]

    # Lloyd iterations
    assign = torch.empty((N,), device=device, dtype=torch.long)
    for _ in range(n_iters):
        c_sq = (centers ** 2).sum(dim=-1)[None, :]  # [1, K]
        for s in range(0, N, chunk_sz):
            e = min(N, s + chunk_sz)
            chunk = pts[s:e]
            dists = (chunk ** 2).sum(dim=-1, keepdim=True) + c_sq - 2.0 * (chunk @ centers.T)
            assign[s:e] = dists.argmin(dim=-1)

        new_centers = torch.zeros_like(centers)
        new_centers.index_add_(0, assign, pts)
        counts = torch.bincount(assign, minlength=K).to(dtype=torch.float32)[:, None]
        empty = counts[:, 0] == 0
        if empty.any():
            # Re-seed empty clusters from random points
            r_idx = torch.randint(0, N, (int(empty.sum().item()),), generator=gen).to(device)
            new_centers[empty] = pts[r_idx]
            counts[empty] = 1.0
        new_centers = new_centers / counts
        if normalize_centers:
            new_centers = F.normalize(new_centers, dim=-1, eps=1e-8)

        shift = (new_centers - centers).norm(dim=-1).max().item()
        centers = new_centers
        if shift < 1e-5:
            break

    return centers.to(orig_device)


def fit_prototypes(
    scene: Scene,
    M: int = 64,
    n_samples: int = 1_000_000,
    seed: int = 0,
    out_dir: str | None = None,
) -> Tensor:
    """Sample training-view teacher features, fit ``M`` spherical k-means prototypes.

    Args:
        scene: Target :class:`Scene` with cached 64x64 PCA features.
        M: Number of prototypes.
        n_samples: Maximum feature vectors sampled across training views.
        seed: Random seed.
        out_dir: Optional teacher cache directory override.

    Returns:
        L2-normalized prototype matrix of shape ``[M, 64]``, dtype ``torch.float32``.
    """
    cache_dir = Path(out_dir) if out_dir is not None else default_teacher_dir(scene.dataset, scene.name)
    proto_path = cache_dir / f"protos_M{M}_seed{seed}.pt"
    if proto_path.exists():
        return torch.load(proto_path, map_location="cpu", weights_only=False).float()

    train_cams = scene.cameras_by_split("train")
    feats = []
    for cam in train_cams:
        fpath = cache_dir / f"{Path(cam.name).stem}.pt"
        if not fpath.exists():
            raise FileNotFoundError(
                f"Cached teacher feature missing for {cam.name}: {fpath}. Run extract_and_cache() first."
            )
        t = torch.load(fpath, map_location="cpu", weights_only=False)  # [64, 64, D]
        feats.append(t.reshape(-1, t.shape[-1]))

    all_feats = torch.cat(feats, dim=0)  # [N_tok, D]
    gen = torch.Generator().manual_seed(seed)
    if all_feats.shape[0] > n_samples:
        idx = torch.randperm(all_feats.shape[0], generator=gen)[:n_samples]
        sampled = all_feats[idx]
    else:
        sampled = all_feats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sampled_norm = F.normalize(sampled.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8)
    protos = kmeans_gpu(sampled_norm, K=M, n_iters=25, seed=seed, normalize_centers=True).cpu()

    torch.save(protos, proto_path)
    return protos


def soft_assign(F_map: Tensor, protos: Tensor, beta: float = 20.0) -> Tensor:
    """Compute pixel-wise prototype soft assignment ``softmax(beta * cos(F_p, c_m))``.

    Args:
        F_map: Feature map ``[..., D]`` (typically ``[H, W, 64]``) float32.
        protos: Prototype matrix ``[M, D]`` float32.
        beta: Inverse temperature scaling cosine similarities.

    Returns:
        Probability tensor ``[..., M]`` (``[H, W, M]``) on ``F_map.device``, float32.
    """
    f_norm = F.normalize(F_map.float(), dim=-1, eps=1e-8)
    p_norm = F.normalize(protos.to(device=F_map.device, dtype=torch.float32), dim=-1, eps=1e-8)
    logits = beta * torch.matmul(f_norm, p_norm.T)
    return torch.softmax(logits, dim=-1)
