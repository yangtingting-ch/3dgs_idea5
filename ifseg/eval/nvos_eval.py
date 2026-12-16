"""Standard NVOS evaluation protocol: reference-view scribbles -> target-view IoU & Acc."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from ifseg.config import load_data_config
from ifseg.data.base import Camera, Scene
from ifseg.eval.metrics import boundary_iou, compute_iou
from ifseg.eval.runner import _resize_mask
from ifseg.interact.session import InteractiveMethod


def load_nvos_scribbles(
    scene: Scene,
    nvos_root: str | Path | None = None,
) -> tuple[Camera, Tensor, Tensor]:
    """Load NVOS reference camera and binary ``(pos_mask, neg_mask)`` at camera resolution."""
    root = Path(nvos_root) if nvos_root is not None else Path(load_data_config()["nvos"]["root"])
    ref_dir = root / "reference_image" / scene.name
    scr_dir = root / "scribbles" / scene.name
    if not ref_dir.is_dir() or not scr_dir.is_dir():
        raise FileNotFoundError(f"NVOS reference/scribbles missing for {scene.name} under {root}")

    ref_files = sorted(p for p in ref_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not ref_files:
        raise FileNotFoundError(f"No reference image in {ref_dir}")
    ref_stem = ref_files[0].stem

    ref_cam = next((c for c in scene.cameras if Path(c.name).stem == ref_stem), None)
    if ref_cam is None:
        raise RuntimeError(f"Reference view '{ref_stem}' not found in scene cameras for {scene.name}")

    pos_files = sorted(scr_dir.glob("pos_*.png"))
    neg_files = sorted(scr_dir.glob("neg_*.png"))
    if not pos_files or not neg_files:
        raise FileNotFoundError(f"Missing pos_*.png or neg_*.png in {scr_dir}")

    def _load_mask(p: Path) -> Tensor:
        arr = np.array(Image.open(p).convert("L"))
        m = torch.from_numpy((arr > 127).astype(np.float32))[None, None]
        if m.shape[-2:] != (ref_cam.height, ref_cam.width):
            m = F.interpolate(m, size=(ref_cam.height, ref_cam.width), mode="nearest")
        return m[0, 0] > 0.5

    return ref_cam, _load_mask(pos_files[0]), _load_mask(neg_files[0])


def sample_scribble_clicks(
    mask: Tensor,
    n_points: int,
    seed: int = 0,
) -> list[tuple[int, int]]:
    """Sample ``n_points`` well-spread ``(x, y)`` pixels from a binary scribble mask."""
    ys, xs = torch.where(mask)
    if ys.numel() == 0:
        return []
    coords = np.stack([xs.cpu().numpy(), ys.cpu().numpy()], axis=1)  # [M, 2] as (x, y)
    if coords.shape[0] <= n_points:
        return [(int(x), int(y)) for x, y in coords]

    rng = np.random.default_rng(seed)
    # Deterministic farthest-point sampling seeded from a random initial scribble pixel
    start = int(rng.integers(0, coords.shape[0]))
    selected = [start]
    dists = np.sum((coords - coords[start]) ** 2, axis=1)
    for _ in range(1, n_points):
        nxt = int(np.argmax(dists))
        selected.append(nxt)
        d_new = np.sum((coords - coords[nxt]) ** 2, axis=1)
        dists = np.minimum(dists, d_new)
    return [(int(coords[i, 0]), int(coords[i, 1])) for i in selected]


def eval_nvos_object(
    method_factory: Callable[[], InteractiveMethod],
    scene: Scene,
    n_pos: int = 10,
    n_neg: int = 10,
    seed: int = 0,
    boundary_dilation: int = 3,
    nvos_root: str | Path | None = None,
) -> dict:
    """Evaluate one NVOS object under standard reference-scribble -> target-view protocol."""
    ref_cam, pos_mask, neg_mask = load_nvos_scribbles(scene, nvos_root=nvos_root)
    pos_pts = sample_scribble_clicks(pos_mask, n_points=n_pos, seed=seed)
    neg_pts = sample_scribble_clicks(neg_mask, n_points=n_neg, seed=seed + 1000)

    obj = scene.objects[0]
    target_view = next(iter(obj.masks.keys()))
    target_cam = scene.camera_map()[target_view]

    method = method_factory()
    method.reset(scene)

    latencies_ms: list[float] = []
    # Interleave positive and negative scribble clicks
    clicks: list[tuple[tuple[int, int], bool]] = []
    for i in range(max(len(pos_pts), len(neg_pts))):
        if i < len(pos_pts):
            clicks.append((pos_pts[i], True))
        if i < len(neg_pts):
            clicks.append((neg_pts[i], False))

    for xy, pos in clicks:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        method.add_click(ref_cam, xy, pos)
        if hasattr(method, "scores"):
            _ = method.scores()  # type: ignore[attr-defined]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    pred = method.render_mask(target_cam)
    gt = _resize_mask(obj.masks[target_view], pred.shape, pred.device)
    iou = compute_iou(pred, gt)
    acc = float((pred == gt).float().mean().item())
    biou = boundary_iou(pred, gt, dilation=boundary_dilation)

    return {
        "scene": scene.name,
        "ref_view": ref_cam.name,
        "target_view": target_view,
        "n_pos": len(pos_pts),
        "n_neg": len(neg_pts),
        "seed": int(seed),
        "iou": float(iou),
        "pixel_acc": float(acc),
        "biou": float(biou),
        "setup_seconds": float(method.setup_seconds()),
        "latencies_ms": latencies_ms,
    }
