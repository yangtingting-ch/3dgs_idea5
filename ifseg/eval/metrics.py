"""Segmentation evaluation metrics: IoU, Boundary IoU, NoC, and mIoU@k."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor


def compute_iou(pred: Tensor, gt: Tensor) -> float:
    """Compute intersection-over-union between two ``[H, W]`` boolean masks."""
    p = pred.bool()
    g = gt.bool()
    inter = int((p & g).sum().item())
    union = int((p | g).sum().item())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def _boundary_band(mask: Tensor, dilation: int) -> np.ndarray:
    """Return pixels inside ``mask`` within Euclidean distance ``<= dilation`` of exterior."""
    m = mask.detach().cpu().numpy().astype(np.uint8)
    if m.sum() == 0:
        return np.zeros_like(m, dtype=bool)
    # Pad by 1 pixel of zeros so image borders act as exterior for distance transform
    padded = np.pad(m, pad_width=1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, distanceType=cv2.DIST_L2, maskSize=cv2.DIST_MASK_PRECISE)
    dist = dist[1:-1, 1:-1]
    return (m > 0) & (dist <= float(dilation))


def boundary_iou(pred: Tensor, gt: Tensor, dilation: int = 3) -> float:
    """Compute Boundary IoU between ``[H, W]`` masks with boundary width ``dilation`` pixels."""
    bp = _boundary_band(pred, dilation)
    bg = _boundary_band(gt, dilation)
    inter = int(np.logical_and(bp, bg).sum())
    union = int(np.logical_or(bp, bg).sum())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def compute_noc(ious: Sequence[float], threshold: float, max_clicks: int = 20) -> int:
    """Return Number of Clicks (1-indexed) to reach ``threshold``, capped at ``max_clicks``."""
    for idx, val in enumerate(ious[:max_clicks], start=1):
        if val >= threshold:
            return idx
    return int(max_clicks)


def compute_miou_at_k(
    ious_per_object: Sequence[Sequence[float]],
    k_list: Sequence[int] = (1, 3, 5),
) -> dict[int, float]:
    """Compute mean IoU across objects after ``k`` clicks for each ``k`` in ``k_list``."""
    out: dict[int, float] = {}
    for k in k_list:
        vals = []
        for seq in ious_per_object:
            if not seq:
                continue
            idx = min(k - 1, len(seq) - 1)
            vals.append(float(seq[idx]))
        out[int(k)] = float(np.mean(vals)) if vals else 0.0
    return out
