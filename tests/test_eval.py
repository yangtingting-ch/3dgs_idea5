"""Tests for Task 4 evaluation metrics, click simulator, gt_lift, subsets, and probe."""

from __future__ import annotations

import pytest
import torch

from ifseg.data.base import Camera, ObjectGT, Scene
from ifseg.eval.click_sim import next_click
from ifseg.eval.gt_lift import lift_gt_labels
from ifseg.eval.metrics import boundary_iou, compute_iou, compute_miou_at_k, compute_noc
from ifseg.eval.probe import eval_linear_probe
from ifseg.gs.model import GaussianModel


def test_click_simulator_first_fn_and_fp() -> None:
    H, W = 64, 64
    gt1 = torch.zeros((H, W), dtype=torch.bool)
    gt1[10:30, 10:30] = True  # 20x20 = 400 px
    gt2 = torch.zeros((H, W), dtype=torch.bool)
    gt2[10:50, 10:50] = True  # 40x40 = 1600 px -> largest GT mask; center (29 or 30, 29 or 30)

    # 1. First click must pick gt2 (largest area) and its distance-transform peak near center
    v, (x, y), pos = next_click({}, {"v1": gt1, "v2": gt2}, ["v1", "v2"], first=True)
    assert v == "v2"
    assert pos is True
    assert 27 <= x <= 32 and 27 <= y <= 32

    # 2. Larger FN region -> positive click inside FN
    pred1 = gt1.clone()
    pred2 = torch.zeros((H, W), dtype=torch.bool)
    pred2[10:30, 10:50] = True  # misses bottom 20x40 = 800 px FN
    pred1[0:10, 0:10] = True    # 10x10 = 100 px FP
    v, (x, y), pos = next_click({"v1": pred1, "v2": pred2}, {"v1": gt1, "v2": gt2}, ["v1", "v2"], first=False)
    assert v == "v2"
    assert pos is True
    assert 30 <= y < 50 and 10 <= x < 50

    # 3. Larger FP region -> negative click inside FP
    pred1_fp = gt1.clone()
    pred2_fp = gt2.clone()
    pred1_fp[35:60, 35:60] = True  # 25x25 = 625 px FP
    v, (x, y), pos = next_click({"v1": pred1_fp, "v2": pred2_fp}, {"v1": gt1, "v2": gt2}, ["v1", "v2"], first=False)
    assert v == "v1"
    assert pos is False
    assert 35 <= x < 60 and 35 <= y < 60


def test_noc_and_miou_at_k() -> None:
    ious_never = [0.1 * i for i in range(1, 9)] * 3
    assert compute_noc(ious_never, threshold=0.85, max_clicks=20) == 20
    assert compute_noc([0.5, 0.86, 0.91], threshold=0.85, max_clicks=20) == 2
    assert compute_noc([0.5, 0.86, 0.91], threshold=0.90, max_clicks=20) == 3

    miou = compute_miou_at_k([[0.5, 0.7, 0.9], [0.3, 0.5]], k_list=[1, 2, 3])
    assert abs(miou[1] - 0.4) < 1e-6
    assert abs(miou[2] - 0.6) < 1e-6
    assert abs(miou[3] - 0.7) < 1e-6


def test_boundary_iou_known_masks() -> None:
    H, W = 64, 64
    gt = torch.zeros((H, W), dtype=torch.bool)
    gt[16:48, 16:48] = True
    assert abs(compute_iou(gt, gt) - 1.0) < 1e-6
    assert abs(boundary_iou(gt, gt, dilation=3) - 1.0) < 1e-6

    # Shift by 20 pixels horizontally -> boundary bands of width 3 overlap minimally
    shifted = torch.zeros((H, W), dtype=torch.bool)
    shifted[16:48, 36:60] = True
    biou = boundary_iou(shifted, gt, dilation=3)
    assert 0.0 <= biou < 0.2

    # Disjoint mask -> boundary IoU == 0.0
    disjoint = torch.zeros((H, W), dtype=torch.bool)
    disjoint[0:8, 0:8] = True
    assert abs(boundary_iou(disjoint, gt, dilation=3) - 0.0) < 1e-6


@pytest.mark.gpu
def test_gt_lift_recovers_known_labels() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    # 2 well-separated Gaussians: left (-0.5, 0, 3.0) = FG, right (+0.5, 0, 3.0) = BG
    # plus 1 off-screen Gaussian = ignore
    means = torch.tensor([[-0.5, 0.0, 3.0], [0.5, 0.0, 3.0], [10.0, 10.0, 3.0]], device="cuda")
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").repeat(3, 1)
    scales = torch.full((3, 3), 0.15, device="cuda")
    opacs = torch.tensor([0.9, 0.9, 0.9], device="cuda")
    sh = torch.zeros((3, 1, 3), device="cuda")
    gs = GaussianModel(means=means, quats=quats, scales=scales, opacities=opacs, sh=sh)

    size = 32
    K = torch.tensor([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    cam = Camera(name="c0", K=K, viewmat=torch.eye(4, dtype=torch.float32), width=size, height=size, image_path="", split="train")
    # Left half of image is foreground mask
    mask = torch.zeros((size, size), dtype=torch.bool)
    mask[:, : size // 2] = True
    obj = ObjectGT(object_id="fg", masks={"c0": mask})
    scene = Scene(name="toy", dataset="toy", cameras=[cam], objects=[obj], gs_path="")

    labels, valid = lift_gt_labels(gs, scene, obj, downscale=1)
    assert valid.tolist() == [True, True, False]
    assert labels[0].item() is True
    assert labels[1].item() is False


def test_eval_linear_probe_separable() -> None:
    torch.manual_seed(0)
    N, D = 400, 8
    y = torch.arange(N) < 200
    valid = torch.ones(N, dtype=torch.bool)
    valid[-20:] = False  # 20 ignore Gaussians
    feats = torch.randn((N, D)) * 0.2
    feats[y, 0] += 2.0
    feats[~y, 0] -= 2.0
    b_mask = torch.arange(N) % 2 == 0
    f_mask = torch.arange(N) % 3 == 0

    res = eval_linear_probe(feats, y, valid, b_mask, f_mask, seed=0)
    assert res["all"] > 0.98
    assert res["boundary"] > 0.98
    assert res["floater"] > 0.98
