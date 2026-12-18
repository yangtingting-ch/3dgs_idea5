"""Unit tests for B3 DenseRaySession: ray attribution beats pure voting on floaters & generalizes."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel
from ifseg.interact.dense_ray import DenseRayCfg, DenseRaySession


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dense_ray_rejects_floater_and_generalizes_to_unseen_gaussian() -> None:
    device = torch.device("cuda")
    # Gaussian 0: semi-transparent floater in front (feature f_bg)
    # Gaussian 1: foreground object behind floater (feature f_fg)
    # Gaussian 2: unobserved back-side foreground Gaussian (feature f_fg, behind camera)
    # Gaussian 3: background Gaussian on right (feature f_bg)
    means = torch.tensor(
        [[-0.3, 0.0, -0.5], [-0.3, 0.0, 0.0], [-0.3, 0.0, 10.0], [0.4, 0.0, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=torch.float32, device=device)
    scales = torch.tensor([[0.2, 0.2, 0.2]] * 4, dtype=torch.float32, device=device)
    opacities = torch.tensor([0.6, 0.95, 0.95, 0.95], dtype=torch.float32, device=device)
    sh = torch.zeros((4, 1, 3), dtype=torch.float32, device=device)
    gs = GaussianModel(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh)

    D = 8
    f_fg = F.normalize(torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32, device=device), dim=-1)
    f_bg = F.normalize(torch.tensor([0, 0, 1, 1, 0, 0, 0, 0], dtype=torch.float32, device=device), dim=-1)
    feats = torch.stack([f_bg, f_fg, f_fg, f_bg], dim=0)

    K = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    vm = torch.eye(4, dtype=torch.float32)
    vm[2, 3] = 3.0
    cam = Camera(name="v0", width=32, height=32, K=K, viewmat=vm, image_path="", split="train")
    scene = Scene(name="toy", dataset="toy", cameras=[cam], objects=[], gs_path="")

    def _mock_mask(c: Camera, pts, lbls):
        m = torch.zeros((c.height, c.width), device=device, dtype=torch.float32)
        m[:, : c.width // 2] = 1.0
        return m, 1.0

    # Inject cached topk + feature map directly (so no disk teacher_dir needed)
    fmap = f_bg.view(1, 1, D).expand(32, 32, D).clone()
    fmap[:, :16] = f_fg

    sess = DenseRaySession(
        gs, scene, feats,
        cfg=DenseRayCfg(kappa=10.0, prior_strength=1.0, use_semantic_prior=True, use_spatial_feats=False),
        downscale=1,
        teacher_dir="/tmp/unused",
        mask_predictor=_mock_mask,
    )
    from ifseg.cuda.topk import topk_weights
    tk = topk_weights(gs, cam, K=16, downscale=1)
    sess._view_topk_cache[cam.name] = (tk.ids.to(torch.long), tk.ws.to(torch.float32), fmap)

    sess.add_click(cam, (8, 16), positive=True)
    s = sess.scores()
    # Foreground Gaussian 1 should be strongly selected, floater 0 suppressed, background 3 rejected
    assert float(s[1]) > 0.75
    assert float(s[1]) > float(s[0]) + 0.25
    assert float(s[3]) < 0.25
    # Unseen foreground Gaussian 2 should generalize via 3D semantic prior!
    assert float(s[2]) > 0.6
