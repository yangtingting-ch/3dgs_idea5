"""Unit tests for Task 8 baseline adapters (LUDVIG, FlashSplat, SAGA)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ifseg.baselines import FlashSplatBaseline, LUDVIGBaseline, SAGABaseline, train_saga_features
from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel


def _make_two_gaussian_scene() -> tuple[GaussianModel, Scene]:
    device = torch.device("cuda")
    means = torch.tensor([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float32, device=device)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    scales = torch.tensor([[0.25, 0.25, 0.25], [0.25, 0.25, 0.25]], dtype=torch.float32, device=device)
    opacities = torch.tensor([0.95, 0.95], dtype=torch.float32, device=device)
    sh = torch.zeros((2, 1, 3), dtype=torch.float32, device=device)
    gs = GaussianModel(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh)

    K = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    vm = torch.eye(4, dtype=torch.float32)
    vm[2, 3] = 3.0
    cam = Camera(name="v0", width=32, height=32, K=K, viewmat=vm, image_path="", split="train")
    scene = Scene(name="toy", dataset="toy", cameras=[cam], objects=[], gs_path="")
    return gs, scene


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_baseline_adapters_toy() -> None:
    gs, scene = _make_two_gaussian_scene()
    cam = scene.cameras[0]

    # 1. LUDVIGBaseline
    feats_lud = F.normalize(torch.eye(2, 8, device="cuda"), dim=-1)
    lud = LUDVIGBaseline(gs, scene, feats_lud, downscale=1)
    lud.add_click(cam, (8, 16), positive=True, pixel_feat=feats_lud[0])
    sel_l = lud.selection()
    assert bool(sel_l[0]) and not bool(sel_l[1])

    # 2. FlashSplatBaseline (calling third_party/FlashSplat multi_instance_opt)
    def _mock_sam(c: Camera, pts, lbls) -> torch.Tensor:
        m = torch.zeros((c.height, c.width), device="cuda", dtype=torch.float32)
        m[:, : c.width // 2] = 1.0
        return m

    fs = FlashSplatBaseline(gs, scene, downscale=1, mask_predictor=_mock_sam)
    fs.add_click(cam, (8, 16), positive=True)
    sel_f = fs.selection()
    assert bool(sel_f[0]) and not bool(sel_f[1])

    # 3. SAGABaseline + train_saga_features
    def _mock_ids(c: Camera) -> torch.Tensor:
        ids = torch.ones((c.height, c.width), device="cuda", dtype=torch.long)
        ids[:, c.width // 2 :] = 2
        return ids

    saga_feats, secs = train_saga_features(gs, scene, dim=16, steps=20, downscale=1, n_views=1, mask_id_fn=_mock_ids)
    assert saga_feats.shape == (2, 16) and secs > 0.0
    saga = SAGABaseline(gs, scene, saga_feats, setup_sec=secs, downscale=1)
    saga.add_click(cam, (9, 16), positive=True)
    sel_s = saga.selection()
    assert bool(sel_s[0]) and not bool(sel_s[1])
