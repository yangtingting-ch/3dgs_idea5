"""Multi-view 3D NoC evaluation runner implementing Section 9 protocol."""

from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import ObjectGT, Scene
from ifseg.eval.click_sim import next_click
from ifseg.eval.metrics import boundary_iou, compute_iou, compute_miou_at_k, compute_noc
from ifseg.interact.session import InteractiveMethod


def resolve_eval_split(scene: Scene, obj: ObjectGT) -> tuple[list[str], list[str]]:
    """Return ``(candidate_click_views, eval_views)`` for ``obj`` in ``scene``."""
    train_ann = [c.name for c in scene.cameras_by_split("train") if c.name in obj.masks]
    test_ann = [c.name for c in scene.cameras_by_split("test") if c.name in obj.masks]

    if train_ann and test_ann:
        return train_ann, test_ann

    all_ann = sorted(obj.masks.keys())
    if len(all_ann) < 2:
        return [], []

    # Ensure largest-area GT view is in candidate_views for the initial click
    first_v, _, _ = next_click({}, obj.masks, all_ann, first=True)
    n_cand = max(1, len(all_ann) // 2) if len(all_ann) >= 3 else 1
    cand = [first_v]
    for v in all_ann:
        if len(cand) >= n_cand:
            break
        if v != first_v:
            cand.append(v)
    cand_set = set(cand)
    ev = [v for v in all_ann if v not in cand_set]
    return cand, ev


def _resize_mask(mask: Tensor, size_hw: tuple[int, int], device: torch.device) -> Tensor:
    m = mask.to(device=device, dtype=torch.bool)
    if m.shape == size_hw:
        return m
    return F.interpolate(m[None, None].float(), size=size_hw, mode="nearest")[0, 0] > 0.5


def run_noc(
    method_factory: Callable[[], InteractiveMethod],
    scene: Scene,
    obj: ObjectGT,
    max_clicks: int = 20,
    iou_thresholds: Sequence[float] = (0.85, 0.90),
    boundary_dilation: int = 3,
    k_list: Sequence[int] = (1, 3, 5),
    candidate_views: list[str] | None = None,
    eval_views: list[str] | None = None,
    click_seed: int = 0,
) -> dict:
    """Run multi-round simulated interactive segmentation on one object.

    Returns:
        Dictionary with ``ious``, ``bious``, ``noc``, ``miou_at_k``, ``final_iou``,
        ``final_biou``, ``setup_seconds``, ``latencies_ms``, and ``clicks``.
    """
    if candidate_views is None or eval_views is None:
        cand, ev = resolve_eval_split(scene, obj)
    else:
        cand, ev = candidate_views, eval_views

    if not cand or not ev:
        return {
            "skipped": True,
            "reason": "insufficient_annotated_views",
            "n_annotated": len(obj.masks),
        }

    cam_map = scene.camera_map()
    method = method_factory()
    method.reset(scene)

    pred_cand: dict[str, Tensor] = {}
    gt_cand_raw = {v: obj.masks[v] for v in cand}

    ious: list[float] = []
    bious: list[float] = []
    latencies_ms: list[float] = []
    click_log: list[dict] = []
    stop_thresh = max(float(t) for t in iou_thresholds) if iou_thresholds else 0.90

    rng = np.random.default_rng(click_seed) if int(click_seed) != 0 else None

    for click_idx in range(1, int(max_clicks) + 1):
        view_name, xy, positive = next_click(
            pred_masks=pred_cand,
            gt_masks=gt_cand_raw,
            candidate_views=cand,
            first=(click_idx == 1),
            rng=rng,
        )
        click_cam = cam_map[view_name]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        method.add_click(click_cam, xy, positive)
        if hasattr(method, "scores"):
            _ = method.scores()  # type: ignore[attr-defined]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        click_log.append({"view": view_name, "xy": list(xy), "positive": bool(positive)})

        # Evaluate on held-out eval_views
        ev_ious: list[float] = []
        ev_bious: list[float] = []
        for v in ev:
            pred = method.render_mask(cam_map[v])
            gt = _resize_mask(obj.masks[v], pred.shape, pred.device)
            ev_ious.append(compute_iou(pred, gt))
            ev_bious.append(boundary_iou(pred, gt, dilation=boundary_dilation))

        mean_iou = float(np.mean(ev_ious))
        mean_biou = float(np.mean(ev_bious))
        ious.append(mean_iou)
        bious.append(mean_biou)

        if mean_iou >= stop_thresh:
            break

        # Update candidate predictions at full camera resolution so next_click returns full-res (x, y)
        for v in cand:
            c_cam = cam_map[v]
            pred = method.render_mask(c_cam)
            pred_cand[v] = _resize_mask(pred, (c_cam.height, c_cam.width), pred.device)

    noc = {
        f"{float(t):.2f}": compute_noc(ious, threshold=float(t), max_clicks=int(max_clicks))
        for t in iou_thresholds
    }
    miou_k = {str(k): v for k, v in compute_miou_at_k([ious], k_list=k_list).items()}

    return {
        "skipped": False,
        "ious": ious,
        "bious": bious,
        "noc": noc,
        "miou_at_k": miou_k,
        "final_iou": ious[-1],
        "final_biou": bious[-1],
        "setup_seconds": float(method.setup_seconds()),
        "latencies_ms": latencies_ms,
        "clicks": click_log,
    }
