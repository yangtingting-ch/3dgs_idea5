"""Tests for Task 9 top-K CUDA kernel and continuous exact E-step EM."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ifseg.cuda.topk import topk_weights
from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import ray_weights
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.lift.exact_em import lift_exact_em


def _make_toy_exact_scene(
    means: list[list[float]],
    opacities: list[float],
    n_cams: int = 8,
    width: int = 32,
    height: int = 32,
    scale_val: float = 0.25,
) -> tuple[GaussianModel, Scene]:
    device = torch.device("cuda")
    N = len(means)
    gs = GaussianModel(
        means=torch.tensor(means, dtype=torch.float32, device=device),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, dtype=torch.float32, device=device),
        scales=torch.full((N, 3), scale_val, dtype=torch.float32, device=device),
        opacities=torch.tensor(opacities, dtype=torch.float32, device=device),
        sh=torch.zeros((N, 1, 3), dtype=torch.float32, device=device),
        sh_degree=0,
    )
    K = torch.tensor(
        [[40.0, 0.0, width / 2.0], [0.0, 40.0, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    cams = []
    for k in range(n_cams):
        viewmat = torch.eye(4, dtype=torch.float32)
        viewmat[2, 3] = 4.0
        cams.append(Camera(name=f"v{k:02d}", width=width, height=height, K=K, viewmat=viewmat, split="train"))
    scene = Scene(dataset="toy", name="exact", cameras=cams, objects=[], gs_path="")
    return gs, scene


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_topk_matches_ray_weights_and_alpha() -> None:
    gs, scene = _make_toy_exact_scene(
        means=[[0.0, 0.0, 0.0], [0.05, -0.05, 0.5], [-0.05, 0.04, 1.0], [0.1, 0.1, 1.5]],
        opacities=[0.6, 0.5, 0.7, 0.8],
        n_cams=1,
        width=32,
        height=32,
        scale_val=0.35,
    )
    cam = scene.cameras[0]
    tk = topk_weights(gs, cam, K=16, downscale=1)
    assert tk.ids.shape == (32, 32, 16)
    assert tk.ws.shape == (32, 32, 16)
    assert tk.alpha.shape == (32, 32)

    out = rasterize(gs, cam, colors=torch.ones((gs.num_gaussians, 1), device="cuda"), downscale=1)
    assert torch.allclose(tk.alpha, out.alpha[..., 0], atol=1e-4, rtol=1e-4)

    for px, py in [(16, 16), (14, 17), (19, 13)]:
        w_ref = ray_weights(gs, cam, (px, py), crop_size=16)
        ids_p = tk.ids[py, px]
        ws_p = tk.ws[py, px]
        valid = ids_p >= 0
        assert torch.allclose(ws_p[valid], w_ref[ids_p[valid].long()], atol=1e-5, rtol=1e-4)
        # Ensure descending weight order
        assert (ws_p[:-1] >= ws_p[1:] - 1e-7).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exact_em_loglik_monotonic_from_random_init() -> None:
    gs, scene = _make_toy_exact_scene(
        means=[[0.0, 0.0, 0.0], [0.2, -0.1, 0.5], [-0.2, 0.2, 1.0]],
        opacities=[0.6, 0.7, 0.8],
        n_cams=4,
    )
    D = 8
    gen = torch.Generator(device="cuda").manual_seed(42)
    target = F.normalize(torch.randn((D,), generator=gen, device="cuda"), dim=-1)
    init_f = F.normalize(torch.randn((gs.num_gaussians, D), generator=gen, device="cuda"), dim=-1)

    res = lift_exact_em(
        gs,
        scene,
        kappa=10.0,
        T=8,
        K=16,
        use_bg=True,
        downscale=1,
        init_f=init_f,
        feat_fn=lambda cam: target.view(1, 1, D).expand(cam.height, cam.width, D).clone(),
    )
    diffs = [b - a for a, b in zip(res.loglik[:-1], res.loglik[1:])]
    assert all(d >= -1e-3 for d in diffs), f"Non-monotonic exact EM loglik: {res.loglik}"
    assert res.loglik[-1] > res.loglik[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exact_em_explaining_away_continuous() -> None:
    device = torch.device("cuda")
    # Gaussian 0 (front, high opacity) at x=0, Gaussian 1 (back, occluded on center views) at x=0.45
    gs = GaussianModel(
        means=torch.tensor([[0.0, 0.0, 0.0], [0.45, 0.0, 0.5]], dtype=torch.float32, device=device),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=torch.float32, device=device),
        scales=torch.tensor([[0.25, 0.25, 0.1], [0.55, 0.55, 0.1]], dtype=torch.float32, device=device),
        opacities=torch.tensor([0.92, 0.90], dtype=torch.float32, device=device),
        sh=torch.zeros((2, 1, 3), dtype=torch.float32, device=device),
        sh_degree=0,
    )
    K_mat = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    cams = []
    for k in range(10):
        vm = torch.eye(4, dtype=torch.float32)
        if k >= 5:
            vm[0, 3] = -1.2
        vm[2, 3] = 4.0
        cams.append(Camera(name=f"v{k}", width=32, height=32, K=K_mat, viewmat=vm, split="train"))
    scene = Scene(dataset="toy", name="ea_cont", cameras=cams, objects=[], gs_path="")

    D = 16
    f_a = torch.zeros((D,), device=device)
    f_a[0] = 1.0
    f_b = torch.zeros((D,), device=device)
    f_b[1] = 1.0

    # Render front visibility weights to assign GT pixel features cleanly
    w_front = []
    for cam in cams:
        out = rasterize(gs, cam, colors=torch.tensor([[1.0], [0.0]], device=device), downscale=1)
        w_front.append(out.image[..., 0] > 0.35)

    def _feat_fn(cam: Camera) -> torch.Tensor:
        idx = int(cam.name[1:])
        m = w_front[idx]
        feat = f_b.view(1, 1, D).expand(32, 32, D).clone()
        feat[m] = f_a
        return feat

    res = lift_exact_em(gs, scene, kappa=15.0, T=15, K=16, use_bg=True, downscale=1, feat_fn=_feat_fn)
    assert float((res.f[0] * f_a).sum().item()) > 0.98
    assert float((res.f[1] * f_b).sum().item()) > 0.98
