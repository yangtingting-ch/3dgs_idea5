"""End-to-end tests for Task 6 ViewerController without launching UI."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ifseg.config import Config
from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel
from ifseg.viewer.app import ViewerController


def _make_viewer_test_scene() -> tuple[GaussianModel, Scene, torch.Tensor]:
    device = torch.device("cuda")
    # 3 distinct Gaussian clusters: 2 foreground clusters + 1 background cluster
    means = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.8, 0.8, 0.0],
            [-0.8, -0.8, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    N, D = 4, 8
    gs = GaussianModel(
        means=means,
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, dtype=torch.float32, device=device),
        scales=torch.full((N, 3), 0.2, dtype=torch.float32, device=device),
        opacities=torch.full((N,), 0.9, dtype=torch.float32, device=device),
        sh=torch.full((N, 1, 3), 0.5, dtype=torch.float32, device=device),
    )
    feats = torch.zeros((N, D), dtype=torch.float32, device=device)
    feats[0, 0] = 1.0
    feats[1, 0] = 1.0
    feats[2, 1] = 1.0
    feats[3, 2] = 1.0
    feats = F.normalize(feats, dim=-1)

    K = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    vm = torch.eye(4, dtype=torch.float32)
    vm[2, 3] = 4.0
    cam = Camera(name="v0", width=32, height=32, K=K, viewmat=vm, image_path="", split="train")
    scene = Scene(name="viewer_toy", dataset="toy", cameras=[cam], objects=[], gs_path="")
    return gs, scene, feats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_viewer_controller_e2e_clicks_export_and_delete(tmp_path: Path) -> None:
    gs, scene, feats = _make_viewer_test_scene()
    cfg = Config()
    cfg.interact.feat_source = "rendered"
    ctrl = ViewerController(gs=gs, scene=scene, feats=feats, cfg=cfg, downscale=1)
    cam = scene.cameras[0]

    # Simulate 3 clicks: 2 positive on center foreground, 1 negative on background
    w_fg0 = torch.tensor([0.9, 0.1, 0.0, 0.0], device="cuda")
    w_fg1 = torch.tensor([0.2, 0.8, 0.0, 0.0], device="cuda")
    w_bg = torch.tensor([0.0, 0.0, 0.9, 0.1], device="cuda")

    ctrl.add_click(cam, (16, 16), positive=True, precomputed_weights=w_fg0, precomputed_pixel_feat=feats[0])
    ctrl.add_click(cam, (17, 16), positive=True, precomputed_weights=w_fg1, precomputed_pixel_feat=feats[1])
    ctrl.add_click(cam, (26, 26), positive=False, precomputed_weights=w_bg, precomputed_pixel_feat=feats[2])

    sel = ctrl.session.selection()
    expected_count = int(sel.sum().item())
    assert expected_count >= 1

    ply_path = tmp_path / "exported_sel.ply"
    exported_count = ctrl.export_ply(ply_path)
    assert exported_count == expected_count
    assert ply_path.exists()

    reloaded = GaussianModel.from_ply(ply_path, device="cuda")
    assert reloaded.num_gaussians == expected_count

    # Render highlight vs deletion preview
    ctrl.highlight_enabled = True
    ctrl.delete_preview = False
    rgb_hl = ctrl.render_view(cam)
    assert rgb_hl.shape == (32, 32, 3)

    ctrl.delete_preview = True
    rgb_del = ctrl.render_view(cam)
    assert rgb_del.shape == (32, 32, 3)
    assert not torch.allclose(rgb_hl, rgb_del)
