"""Click representation, sparse ray weights, feature lookup, and responsibilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.cuda.topk import topk_weights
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
        center_feat: Responsibility-weighted Gaussian feature center ``[D]`` (or ``[M]``).
        center_pos: Responsibility-weighted 3D Gaussian mean ``[3]``.
    """

    cam: Camera
    pixel_xy: tuple[int, int]
    positive: bool
    indices: Tensor
    responsibilities: Tensor
    center_feat: Tensor | None = None
    center_pos: Tensor | None = None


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
    """Extract normalized 2D feature ``F_p`` (or ``pi_p`` in discrete mode) at ``pixel_xy``."""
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


def _sparse_ray_weights(
    gs: GaussianModel,
    cam: Camera,
    pixel_xy: tuple[int, int],
    crop_size: int,
    min_ray_weight: float,
    use_topk: bool,
) -> tuple[Tensor, Tensor]:
    """Return ``(active_indices [K_act], active_weights [K_act])`` for a single pixel."""
    if use_topk:
        patched = crop_camera(cam, pixel_xy, size=crop_size)
        tk = topk_weights(gs, patched, K=16, downscale=1)
        cx = crop_size // 2
        cy = crop_size // 2
        ids = tk.ids[cy, cx].long()
        ws = tk.ws[cy, cx]
        keep = (ids >= 0) & (ws >= float(min_ray_weight))
        if keep.any():
            return ids[keep], ws[keep]
        valid = ids >= 0
        if valid.any():
            return ids[valid][:1], ws[valid][:1].clamp_min(1e-6)

    w = ray_weights(gs, cam, pixel_xy, crop_size=crop_size)
    active = torch.where(w >= float(min_ray_weight))[0]
    if active.numel() == 0:
        best = int(torch.argmax(w).item())
        return (
            torch.tensor([best], dtype=torch.long, device=gs.device),
            torch.ones((1,), dtype=torch.float32, device=gs.device),
        )
    return active, w[active]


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
    use_topk: bool = True,
    precomputed_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute sparse active Gaussian indices and normalized click responsibilities."""
    if precomputed_weights is not None:
        w = precomputed_weights.to(device=gs.device, dtype=torch.float32)
        active = torch.where(w >= float(min_ray_weight))[0]
        if active.numel() == 0:
            best = int(torch.argmax(w).item())
            return (
                torch.tensor([best], dtype=torch.long, device=gs.device),
                torch.ones((1,), dtype=torch.float32, device=gs.device),
            )
        w_act = w[active]
    else:
        active, w_act = _sparse_ray_weights(
            gs=gs,
            cam=cam,
            pixel_xy=pixel_xy,
            crop_size=crop_size,
            min_ray_weight=min_ray_weight,
            use_topk=use_topk,
        )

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
