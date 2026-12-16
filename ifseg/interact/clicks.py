"""Click representation, sparse ray weights, feature lookup, and responsibilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import ray_weights
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import crop_camera, rasterize
from ifseg.teacher.prototypes import soft_assign
from ifseg.teacher.sam2_features import load_features


@dataclass
class Click:
    """Single user click with precomputed sparse Gaussian responsibilities.

    Attributes:
        cam: Source :class:`Camera`.
        pixel_xy: Pixel coordinates ``(x, y)`` in camera resolution.
        positive: ``True`` for foreground click, ``False`` for background click.
        indices: Active Gaussian indices ``[K_act]`` int64 on device.
        responsibilities: Normalized responsibilities ``[K_act]`` float32 summing to 1.
    """

    cam: Camera
    pixel_xy: tuple[int, int]
    positive: bool
    indices: Tensor
    responsibilities: Tensor


def click_feature(
    gs: GaussianModel,
    scene: Scene,
    cam: Camera,
    pixel_xy: tuple[int, int],
    feats: Tensor,
    mode: str = "continuous",
    feat_source: str = "teacher",
    protos: Tensor | None = None,
    beta: float = 20.0,
    crop_size: int = 16,
    teacher_dir: str | None = None,
    teacher_cache: dict[str, Tensor] | None = None,
) -> Tensor:
    """Extract normalized 2D feature ``F_p`` (or ``pi_p`` in discrete mode) at ``pixel_xy``.

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        scene: Target :class:`Scene`.
        cam: Clicked :class:`Camera`.
        pixel_xy: Pixel coordinates ``(x, y)`` in ``cam`` resolution.
        feats: Per-Gaussian features ``[N, D]`` (continuous) or ``[N, M]`` (discrete).
        mode: ``"continuous"`` or ``"discrete"``.
        feat_source: ``"teacher"`` (SAM2 + PCA cached per view) or ``"rendered"``.
        protos: Prototype matrix ``[M, D]`` required when ``mode == "discrete"`` and
            ``feat_source == "teacher"``.
        beta: Softmax temperature for discrete prototype assignment.
        crop_size: Patch size for ``feat_source == "rendered"``.
        teacher_dir: Optional teacher cache directory override.
        teacher_cache: Optional in-memory per-camera cache ``cam.name -> [H, W, D]``.

    Returns:
        1D tensor ``[D]`` (continuous unit vector) or ``[M]`` (discrete simplex) on ``gs.device``.
    """
    px, py = int(pixel_xy[0]), int(pixel_xy[1])
    device = gs.device

    if feat_source == "teacher":
        if teacher_cache is not None and cam.name in teacher_cache:
            fmap = teacher_cache[cam.name]
        else:
            fmap = load_features(scene, cam, (cam.height, cam.width), out_dir=teacher_dir).to(device)
            if teacher_cache is not None:
                teacher_cache[cam.name] = fmap
        vec = fmap[py, px].to(device=device, dtype=torch.float32)
        if mode == "continuous":
            return F.normalize(vec, dim=-1, eps=1e-8)
        if mode == "discrete":
            if protos is None:
                raise ValueError("protos is required when mode='discrete' and feat_source='teacher'.")
            return soft_assign(vec[None, None, :], protos.to(device=device, dtype=torch.float32), beta=beta)[0, 0]
        raise ValueError(f"Unknown mode: {mode}")

    if feat_source == "rendered":
        patched = crop_camera(cam, (px, py), size=crop_size)
        cx = crop_size // 2
        cy = crop_size // 2
        with torch.no_grad():
            out = rasterize(gs, patched, colors=feats, downscale=1)
        alpha = out.alpha[cy, cx, 0].clamp_min(1e-6)
        vec = out.image[cy, cx] / alpha
        if mode == "continuous":
            return F.normalize(vec, dim=-1, eps=1e-8)
        if mode == "discrete":
            vec = vec.clamp_min(0.0)
            s = vec.sum()
            return vec / s if s > 1e-8 else torch.full_like(vec, 1.0 / vec.numel())
        raise ValueError(f"Unknown mode: {mode}")

    raise ValueError(f"Unknown feat_source: {feat_source}")


def ray_responsibilities(
    gs: GaussianModel,
    cam: Camera,
    pixel_xy: tuple[int, int],
    feats: Tensor,
    pixel_feat: Tensor,
    mode: str = "continuous",
    credit: str = "ray",
    kappa: float = 5.0,
    crop_size: int = 16,
    min_ray_weight: float = 1e-4,
    precomputed_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute sparse active Gaussian indices and normalized click responsibilities.

    Args:
        gs: :class:`GaussianModel` on CUDA device.
        cam: Clicked :class:`Camera`.
        pixel_xy: Pixel coordinates ``(x, y)``.
        feats: Per-Gaussian features ``[N, D]`` (unit vectors) or ``[N, M]`` (simplex).
        pixel_feat: Pixel target feature ``[D]`` or ``[M]`` on ``gs.device``.
        mode: ``"continuous"`` or ``"discrete"``.
        credit: ``"ray"`` (termination weight * feature affinity) or ``"seed"``
            (top Gaussians summing to 50% of ray weight).
        kappa: vMF concentration for continuous ``credit == "ray"`` (``kappa=0`` -> pure weights).
        crop_size: Virtual crop patch size for :func:`ray_weights`.
        min_ray_weight: Minimum weight threshold to keep a Gaussian active.
        precomputed_weights: Optional ``[N]`` weight tensor (for unit tests).

    Returns:
        ``(indices [K_act] int64, responsibilities [K_act] float32)`` summing to 1.
    """
    w = (
        precomputed_weights.to(device=gs.device, dtype=torch.float32)
        if precomputed_weights is not None
        else ray_weights(gs, cam, pixel_xy, crop_size=crop_size)
    )
    active = torch.where(w >= float(min_ray_weight))[0]
    if active.numel() == 0:
        # Fallback to single highest-weight Gaussian if all are tiny
        best = int(torch.argmax(w).item())
        return torch.tensor([best], dtype=torch.long, device=gs.device), torch.ones((1,), dtype=torch.float32, device=gs.device)

    w_act = w[active]
    if credit == "seed":
        order = torch.argsort(w_act, descending=True)
        w_sorted = w_act[order]
        cum = torch.cumsum(w_sorted, dim=0)
        k = int((cum < 0.5 * w_sorted.sum()).sum().item()) + 1
        k = min(k, int(order.numel()))
        seed_idx = active[order[:k]]
        seed_w = w_sorted[:k]
        return seed_idx, seed_w / seed_w.sum().clamp_min(1e-12)

    if credit == "ray":
        f_act = feats[active].to(dtype=torch.float32)
        pf = pixel_feat.to(device=gs.device, dtype=torch.float32)
        if mode == "continuous":
            if float(kappa) == 0.0:
                r = w_act / w_act.sum().clamp_min(1e-12)
                return active, r
            logits = torch.log(w_act.clamp_min(1e-12)) + float(kappa) * (f_act @ pf)
            r = torch.softmax(logits, dim=0)
            return active, r
        if mode == "discrete":
            affinity = (f_act @ pf).clamp_min(0.0)
            raw = w_act * affinity
            s = raw.sum()
            if s > 1e-12:
                return active, raw / s
            return active, w_act / w_act.sum().clamp_min(1e-12)
        raise ValueError(f"Unknown mode: {mode}")

    raise ValueError(f"Unknown credit mode: {credit}")
