"""Tests for EM mixture distillation: monotonicity, LUDVIG special case, explaining away, concavity."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ifseg.data.base import Camera, ObjectGT, Scene
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.lift.em import lift_em
from ifseg.lift.ludvig import lift_mean


def _make_camera(name: str, tx: float = 0.0, ty: float = 0.0, size: int = 32) -> Camera:
    K = torch.tensor(
        [[float(size), 0.0, size / 2.0], [0.0, float(size), size / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    viewmat = torch.eye(4, dtype=torch.float32)
    viewmat[0, 3] = tx
    viewmat[1, 3] = ty
    return Camera(name=name, K=K, viewmat=viewmat, width=size, height=size, image_path="", split="train")


def _make_toy_gs(means: torch.Tensor, scales: torch.Tensor, opacities: torch.Tensor) -> GaussianModel:
    n = means.shape[0]
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").repeat(n, 1)
    sh = torch.zeros((n, 1, 3), device="cuda")
    return GaussianModel(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh)


@pytest.mark.gpu
def test_em_loglik_monotonic() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(0)
    N, M, size = 30, 6, 32
    means = torch.empty((N, 3), device="cuda").uniform_(-0.6, 0.6)
    means[:, 2] = torch.empty((N,), device="cuda").uniform_(2.0, 4.0)
    scales = torch.full((N, 3), 0.15, device="cuda")
    opacs = torch.empty((N,), device="cuda").uniform_(0.3, 0.85)
    gs = _make_toy_gs(means, scales, opacs)

    cams = [_make_camera("c0", tx=0.0, size=size), _make_camera("c1", tx=0.25, size=size)]
    scene = Scene(name="toy", dataset="toy", cameras=cams, objects=[], gs_path="")
    protos = torch.eye(M)
    pi_maps = {
        c.name: torch.softmax(2.0 * torch.randn((size, size, M), device="cuda"), dim=-1)
        for c in cams
    }

    res = lift_em(
        gs, scene, protos, a0=1.0, T=10, use_bg=True, downscale=1, pi_fn=lambda c: pi_maps[c.name]
    )
    assert len(res.loglik) == 11
    for t in range(len(res.loglik) - 1):
        assert res.loglik[t + 1] >= res.loglik[t] - 1e-6, (
            f"Log-likelihood decreased at step {t}: {res.loglik[t]} -> {res.loglik[t + 1]}"
        )
    assert torch.allclose(res.q.sum(dim=-1), torch.ones(N, device="cuda"), atol=1e-5)


@pytest.mark.gpu
def test_em_one_step_matches_ludvig_when_alpha_one() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(1)
    size, M = 32, 6
    # 20 foreground Gaussians + 45 backdrop Gaussians (opacity=0.2) so alpha_p hits gsplat's
    # ceiling (~0.99988..0.99990) uniformly everywhere without premature next_T <= 1e-4 truncation.
    n_fg = 20
    fg_means = torch.empty((n_fg, 3), device="cuda").uniform_(-0.5, 0.5)
    fg_means[:, 2] = torch.empty((n_fg,), device="cuda").uniform_(2.0, 3.5)
    fg_scales = torch.full((n_fg, 3), 0.12, device="cuda")
    fg_opacs = torch.empty((n_fg,), device="cuda").uniform_(0.2, 0.7)

    bg_means = torch.tensor([[0.0, 0.0, 8.0 + 0.1 * k] for k in range(45)], device="cuda")
    bg_scales = torch.full((45, 3), 25.0, device="cuda")
    bg_opacs = torch.full((45,), 0.2, device="cuda")

    gs = _make_toy_gs(
        torch.cat([fg_means, bg_means], dim=0),
        torch.cat([fg_scales, bg_scales], dim=0),
        torch.cat([fg_opacs, bg_opacs], dim=0),
    )
    cam = _make_camera("c0", size=size)
    # Verify alpha_p === 1 across all pixels (up to gsplat's 1e-4 transmittance cutoff)
    alpha = rasterize(gs, cam, colors=torch.zeros((gs.num_gaussians, 1), device="cuda")).alpha
    assert (alpha - 1.0).abs().max().item() < 2e-4

    scene = Scene(name="toy", dataset="toy", cameras=[cam], objects=[], gs_path="")
    protos = torch.eye(M)
    pi_map = torch.softmax(3.0 * torch.randn((size, size, M), device="cuda"), dim=-1)

    res = lift_em(gs, scene, protos, a0=1.0, T=1, use_bg=False, downscale=1, pi_fn=lambda _c: pi_map)
    q_ludvig = lift_mean(gs, scene, lambda _c: pi_map, D=M, downscale=1)

    # Compare on visible Gaussians (backdrop #2 is completely occluded by backdrop #1)
    visible = q_ludvig.sum(dim=-1) > 1e-6
    err = (res.q[visible] - q_ludvig[visible]).abs().max().item()
    assert err < 1e-5, f"1-step EM vs LUDVIG max error {err:.2e} >= 1e-5"


@pytest.mark.gpu
def test_em_explaining_away_beats_ludvig() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    # Front Gaussian (index 0) at (0,0,2.0) occludes Back Gaussian (index 1) at (0,0,4.0)
    # in 10 front views (where pi == proto a=0), while 2 side views see only Back (pi == proto b=1).
    size, M = 32, 4
    proto_a, proto_b = 0, 1
    means = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]], device="cuda")
    scales = torch.tensor([[0.22, 0.22, 0.05], [0.22, 0.22, 0.05]], device="cuda")
    opacs = torch.tensor([0.9, 0.9], device="cuda")
    gs = _make_toy_gs(means, scales, opacs)

    front_cams = [_make_camera(f"front_{i}", tx=0.0, size=size) for i in range(10)]
    # Shift camera far enough in +x so front Gaussian (z=2) moves out of frame while back (z=4) remains
    # At tx=2.2: u_front = 32*(2.2/2)+16 = 51.2 (outside [0,32]), u_back = 32*(2.2/4)+16 = 33.6?
    # Use tx=1.7: u_front = 32*(1.7/2)+16 = 43.2 (outside), u_back = 32*(1.7/4)+16 = 29.6 (inside [0,32]!)
    back_cams = [_make_camera(f"back_{i}", tx=1.55, size=size) for i in range(2)]
    cams = front_cams + back_cams
    scene = Scene(name="away", dataset="toy", cameras=cams, objects=[], gs_path="")
    protos = torch.eye(M)

    pi_a = torch.full((size, size, M), 0.01, device="cuda")
    pi_a[..., proto_a] = 0.97
    pi_b = torch.full((size, size, M), 0.01, device="cuda")
    pi_b[..., proto_b] = 0.97

    def _pi_fn(c: Camera) -> torch.Tensor:
        return pi_a if c.name.startswith("front_") else pi_b

    q_lud = lift_mean(gs, scene, _pi_fn, D=M, downscale=1)
    res_em = lift_em(gs, scene, protos, a0=1.0, T=15, use_bg=True, downscale=1, pi_fn=_pi_fn)

    assert res_em.q[0].argmax().item() == proto_a
    assert res_em.q[1].argmax().item() == proto_b
    # LUDVIG confuses at least one Gaussian (back Gaussian gets pulled to proto_a)
    assert not (q_lud[0].argmax().item() == proto_a and q_lud[1].argmax().item() == proto_b)


@pytest.mark.gpu
def test_em_concavity_converges_from_random_inits() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(42)
    N, M, size = 10, 4, 24
    means = torch.empty((N, 3), device="cuda").uniform_(-0.4, 0.4)
    means[:, 2] = torch.empty((N,), device="cuda").uniform_(2.0, 4.0)
    scales = torch.full((N, 3), 0.16, device="cuda")
    opacs = torch.empty((N,), device="cuda").uniform_(0.4, 0.85)
    gs = _make_toy_gs(means, scales, opacs)

    cams = [_make_camera(f"c{i}", tx=0.15 * (i - 1), size=size) for i in range(3)]
    scene = Scene(name="concav", dataset="toy", cameras=cams, objects=[], gs_path="")
    protos = torch.eye(M)
    pi_maps = {
        c.name: torch.softmax(3.0 * torch.randn((size, size, M), device="cuda"), dim=-1)
        for c in cams
    }

    finals = []
    for seed in (1, 2, 3):
        g = torch.Generator(device="cuda").manual_seed(seed)
        init_q = torch.rand((N, M), device="cuda", generator=g) + 0.1
        init_q = init_q / init_q.sum(dim=-1, keepdim=True)
        res = lift_em(
            gs,
            scene,
            protos,
            a0=1.1,
            T=250,
            use_bg=True,
            downscale=1,
            init_q=init_q,
            pi_fn=lambda c: pi_maps[c.name],
        )
        finals.append(res.loglik[-1])

    spread = max(finals) - min(finals)
    assert spread < 1e-4, f"Converged log-likelihoods differ across initializations: {finals} (spread={spread})"
