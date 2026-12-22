"""F1 verification tests for ScanNet 3DGS dataset and pretrained SceneSplat backbone."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ifseg.feedforward.backbone import DEFAULT_SCENESPLAT_CKPT, SceneSplatBackbone
from ifseg.feedforward.dataset import (
    DEFAULT_SCANNET_3DGS_ROOT,
    list_scannet_3dgs_scenes,
    load_scannet_3dgs_scene,
)


@pytest.mark.skipif(not DEFAULT_SCANNET_3DGS_ROOT.is_dir(), reason="ScanNet 3DGS dataset not present")
def test_scannet_3dgs_dataset_loads_train_and_val() -> None:
    tr = list_scannet_3dgs_scenes("train")
    va = list_scannet_3dgs_scenes("val")
    assert len(tr) == 50
    assert len(va) == 5

    sample = load_scannet_3dgs_scene(va[0], split="val")
    N = sample["coord"].shape[0]
    assert N > 100_000
    assert sample["color"].shape == (N, 3)
    assert sample["opacity"].shape == (N, 1)
    assert sample["quat"].shape == (N, 4)
    assert sample["scale"].shape == (N, 3)
    assert sample["quality"].shape == (N, 5)
    assert len(sample["valid_instances"]) >= 5


@pytest.mark.skipif(
    not (torch.cuda.is_available() and DEFAULT_SCENESPLAT_CKPT.is_file() and DEFAULT_SCANNET_3DGS_ROOT.is_dir()),
    reason="CUDA, SceneSplat checkpoint, and ScanNet 3DGS required",
)
def test_scenesplat_backbone_strict_load_and_forward() -> None:
    backbone = SceneSplatBackbone(grid_size=0.02, device="cuda")
    va = list_scannet_3dgs_scenes("val")
    sample = load_scannet_3dgs_scene(va[0], split="val")
    enc = backbone.encode_scene(sample)

    M = enc["voxel_coord"].shape[0]
    N = sample["coord"].shape[0]
    assert M > 10_000
    assert enc["voxel_feat"].shape == (M, 768)
    assert enc["voxel_quality"].shape == (M, 5)
    assert enc["inverse"].shape == (N,)
    assert int(enc["inverse"].max()) == M - 1
    assert torch.isfinite(enc["voxel_feat"].float()).all()
