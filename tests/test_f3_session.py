"""Unit tests for FeedForward3DGSSession (F3) in both pure3d and guided2d modes."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from ifseg.data.base import Camera, Scene
from ifseg.feedforward.decoder import DecoderCfg, GaussianInteractiveDecoder
from ifseg.feedforward.session import FeedForward3DGSSession, FeedForwardSessionCfg
from ifseg.gs.model import GaussianModel


def _make_synthetic_scene(device: str = "cuda"):
    torch.manual_seed(0)
    N = 256
    means = torch.randn((N, 3), device=device) * 0.5
    means[:, 2] += 3.0
    quats = torch.zeros((N, 4), device=device)
    quats[:, 0] = 1.0
    scales = torch.full((N, 3), 0.05, device=device)
    opacities = torch.full((N,), 0.9, device=device)
    sh = torch.zeros((N, 1, 3), device=device)
    gs = GaussianModel(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh)

    cam = Camera(
        name="cam0",
        image_path="",
        width=64,
        height=64,
        K=torch.tensor([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=torch.float32),
        viewmat=torch.eye(4, dtype=torch.float32),
        split="train",
    )
    scene = Scene(dataset="synth", name="s0", gs_path="", cameras=[cam], objects=[])
    M = 64
    vox_cache = {
        "voxel_coord": means[:M].cpu(),
        "voxel_feat": F.normalize(torch.randn((M, 768)), dim=-1).to(torch.float16),
        "voxel_quality": torch.rand((M, 5)),
        "inverse": (torch.arange(N) % M).to(torch.int64),
    }
    return gs, scene, cam, vox_cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_feedforward_session_pure3d_and_guided2d():
    gs, scene, cam, vox_cache = _make_synthetic_scene("cuda")
    dec = GaussianInteractiveDecoder(DecoderCfg(max_super_tokens=32, super_grid_size=0.5)).cuda().eval()

    # Pure-3D mode
    s_p3d = FeedForward3DGSSession(
        gs, scene, dec, vox_cache, cfg=FeedForwardSessionCfg(mode="pure3d"), downscale=1
    )
    s_p3d.add_click(cam, (32, 32), positive=True)
    assert s_p3d.scores().shape == (gs.num_gaussians,)
    assert torch.isfinite(s_p3d.scores()).all()
    m1 = s_p3d.render_mask(cam, downscale=1)
    assert m1.shape == (64, 64) and m1.dtype == torch.bool

    # 2D-3D Guided mode with mock predictor
    def mock_pred(c, pts, lbls):
        p = torch.zeros((64, 64), dtype=torch.float32)
        p[20:44, 20:44] = 0.9
        return p, 0.95

    s_g2d = FeedForward3DGSSession(
        gs, scene, dec, vox_cache, cfg=FeedForwardSessionCfg(mode="guided2d"), downscale=1, mask_predictor=mock_pred
    )
    s_g2d.add_click(cam, (32, 32), positive=True)
    s_g2d.add_click(cam, (5, 5), positive=False)
    assert s_g2d.scores().shape == (gs.num_gaussians,)
    assert torch.isfinite(s_g2d.scores()).all()
    assert not torch.allclose(s_p3d.scores(), s_g2d.scores())
