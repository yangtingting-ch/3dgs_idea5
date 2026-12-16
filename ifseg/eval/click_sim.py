"""RITM-style multi-view interactive click simulator."""

from __future__ import annotations

import cv2
import numpy as np
from torch import Tensor


def _max_dt_point(region: np.ndarray, rng: np.random.Generator | None = None) -> tuple[int, int]:
    """Return ``(x, y)`` of the pixel furthest from the boundary inside ``region``.

    When ``rng`` is provided (multi-seed perturbation), sample uniformly inside the
    interior core (``dist >= 0.8 * max_dist``) so clicks stay well inside ``region``.
    """
    padded = np.pad(region.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, distanceType=cv2.DIST_L2, maskSize=cv2.DIST_MASK_PRECISE)
    dist = dist[1:-1, 1:-1]
    if rng is not None:
        max_d = float(dist.max())
        ys, xs = np.where(dist >= max(0.8 * max_d, 1e-6))
        if ys.size > 0:
            idx = int(rng.integers(0, ys.size))
            return int(xs[idx]), int(ys[idx])
    flat_idx = int(np.argmax(dist))
    y, x = np.unravel_index(flat_idx, dist.shape)
    return int(x), int(y)


def next_click(
    pred_masks: dict[str, Tensor],
    gt_masks: dict[str, Tensor],
    candidate_views: list[str],
    first: bool,
    rng: np.random.Generator | None = None,
) -> tuple[str, tuple[int, int], bool]:
    """Select the next simulated user click across ``candidate_views``.

    Args:
        pred_masks: Mapping ``camera.name -> [H, W] bool`` predicted masks.
        gt_masks: Mapping ``camera.name -> [H, W] bool`` ground-truth masks.
        candidate_views: Candidate view names eligible for clicking.
        first: If True, select the largest-area GT view and place a positive click
            at the maximum of its distance transform.

    Returns:
        ``(view_name, (x, y), positive)`` where ``positive=True`` for foreground/FN
        and ``False`` for background/FP.
    """
    valid_views = [v for v in candidate_views if v in gt_masks]
    if not valid_views:
        raise ValueError("No candidate views have ground-truth masks.")

    if first:
        best_view = max(valid_views, key=lambda v: int(gt_masks[v].sum().item()))
        gt_np = gt_masks[best_view].detach().cpu().numpy().astype(bool)
        if not gt_np.any():
            h, w = gt_np.shape
            return best_view, (w // 2, h // 2), True
        return best_view, _max_dt_point(gt_np, rng=rng), True

    best_area = -1
    best_view = valid_views[0]
    best_region: np.ndarray | None = None
    best_positive = True

    for v in valid_views:
        gt_np = gt_masks[v].detach().cpu().numpy().astype(bool)
        pred_np = (
            pred_masks[v].detach().cpu().numpy().astype(bool)
            if v in pred_masks
            else np.zeros_like(gt_np, dtype=bool)
        )
        for region, is_pos in ((gt_np & (~pred_np), True), ((~gt_np) & pred_np, False)):
            if not region.any():
                continue
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                region.astype(np.uint8), connectivity=8
            )
            if num_labels <= 1:
                continue
            areas = stats[1:, cv2.CC_STAT_AREA]
            comp_idx = int(np.argmax(areas)) + 1
            area = int(stats[comp_idx, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_view = v
                best_region = labels == comp_idx
                best_positive = is_pos

    if best_region is None:
        # Fallback if prediction matches GT perfectly on all candidate views
        best_view = max(valid_views, key=lambda v: int(gt_masks[v].sum().item()))
        gt_np = gt_masks[best_view].detach().cpu().numpy().astype(bool)
        return best_view, _max_dt_point(gt_np, rng=rng), True

    return best_view, _max_dt_point(best_region, rng=rng), best_positive
