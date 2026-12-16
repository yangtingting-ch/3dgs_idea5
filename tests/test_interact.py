"""Tests for Task 5 ray-level click likelihood, InteractiveSession, and GPU latency."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ifseg.config import InteractCfg
from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel
from ifseg.interact.clicks import ray_responsibilities
from ifseg.interact.session import InteractiveSession


def _make_dummy_gs_and_scene(N: int, D: int, device: str = "cuda") -> tuple[GaussianModel, Scene, torch.Tensor]:
    gs = GaussianModel(
        means=torch.zeros((N, 3), dtype=torch.float32, device=device),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).expand(N, 4).clone(),
        scales=torch.full((N, 3), 0.1, dtype=torch.float32, device=device),
        opacities=torch.full((N,), 0.8, dtype=torch.float32, device=device),
        sh=torch.zeros((N, 1, 3), dtype=torch.float32, device=device),
    )
    K = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    vm = torch.eye(4, dtype=torch.float32)
    vm[2, 3] = 4.0
    cam = Camera(name="v0", width=32, height=32, K=K, viewmat=vm, image_path="", split="train")
    scene = Scene(name="toy_interact", dataset="toy", cameras=[cam], objects=[], gs_path="")
    feats = torch.zeros((N, D), dtype=torch.float32, device=device)
    return gs, scene, feats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_synthetic_ray_credit_vs_seed_floater() -> None:
    gs, scene, feats = _make_dummy_gs_and_scene(N=4, D=8)
    # Gaussian 0: front floater (feature f_a) with larger weight 0.65
    # Gaussian 1: back object (feature f_b orthogonal to f_a) with weight 0.35
    f_a = torch.zeros((8,), device="cuda"); f_a[0] = 1.0
    f_b = torch.zeros((8,), device="cuda"); f_b[1] = 1.0
    feats[0] = f_a
    feats[1] = f_b
    feats[2] = f_a
    feats[3] = f_a

    w = torch.tensor([0.65, 0.35, 0.0, 0.0], device="cuda")
    idx_ray, r_ray = ray_responsibilities(
        gs, scene.cameras[0], (16, 16), feats=feats, pixel_feat=f_b,
        mode="continuous", credit="ray", kappa=5.0, precomputed_weights=w,
    )
    r_back_ray = float(r_ray[idx_ray == 1].sum().item())
    assert r_back_ray > 0.8, f"Expected ray credit on back object > 0.8, got {r_back_ray}"

    idx_seed, r_seed = ray_responsibilities(
        gs, scene.cameras[0], (16, 16), feats=feats, pixel_feat=f_b,
        mode="continuous", credit="seed", kappa=5.0, precomputed_weights=w,
    )
    # Seed picks only the front floater (0.65 >= 0.5 * 1.0)
    assert int((idx_seed == 0).sum().item()) == 1
    assert float(r_seed[idx_seed == 1].sum().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ray_kappa_zero_and_discrete_mode() -> None:
    gs, scene, feats = _make_dummy_gs_and_scene(N=2, D=4)
    feats[0, 0] = 1.0
    feats[1, 1] = 1.0
    w = torch.tensor([0.7, 0.3], device="cuda")

    _, r0 = ray_responsibilities(
        gs, scene.cameras[0], (16, 16), feats=feats, pixel_feat=feats[1],
        mode="continuous", credit="ray", kappa=0.0, precomputed_weights=w,
    )
    assert torch.allclose(r0, w, atol=1e-6)

    q = torch.tensor([[0.9, 0.1], [0.1, 0.9]], device="cuda")
    pi = torch.tensor([0.0, 1.0], device="cuda")
    _, r_disc = ray_responsibilities(
        gs, scene.cameras[0], (16, 16), feats=q, pixel_feat=pi,
        mode="discrete", credit="ray", precomputed_weights=w,
    )
    expected = torch.tensor([0.7 * 0.1, 0.3 * 0.9], device="cuda")
    expected = expected / expected.sum()
    assert torch.allclose(r_disc, expected, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_positive_only_clicks_respect_prior_rho() -> None:
    N, D = 200, 16
    gs, scene, _ = _make_dummy_gs_and_scene(N=N, D=D)
    gen = torch.Generator(device="cuda").manual_seed(0)
    feats = F.normalize(torch.randn((N, D), generator=gen, device="cuda"), dim=-1)
    # Make first 20 Gaussians share a distinct cluster feature
    fg_feat = torch.zeros((D,), device="cuda"); fg_feat[0] = 1.0
    feats[:20] = fg_feat

    cfg = InteractCfg(rho=0.05, lam=0.01, lbfgs_steps=50)
    sess = InteractiveSession(gs, scene, feats, cfg=cfg, mode="continuous", credit="ray")
    w = torch.zeros((N,), device="cuda")
    w[0] = 1.0
    sess.add_click(scene.cameras[0], (16, 16), positive=True, precomputed_weights=w, precomputed_pixel_feat=fg_feat)

    sel_ratio = float(sess.selection().float().mean().item())
    assert 0.0 < sel_ratio < 0.5, f"Expected 0 < selection ratio < 0.5, got {sel_ratio}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_undo_restores_exact_theta() -> None:
    N, D = 32, 8
    gs, scene, _ = _make_dummy_gs_and_scene(N=N, D=D)
    gen = torch.Generator(device="cuda").manual_seed(1)
    feats = F.normalize(torch.randn((N, D), generator=gen, device="cuda"), dim=-1)
    sess = InteractiveSession(gs, scene, feats, cfg=InteractCfg())

    w0 = torch.zeros((N,), device="cuda"); w0[0] = 1.0
    w1 = torch.zeros((N,), device="cuda"); w1[5] = 1.0
    sess.add_click(scene.cameras[0], (10, 10), positive=True, precomputed_weights=w0, precomputed_pixel_feat=feats[0])
    theta_after_first = sess.theta.clone()
    scores_after_first = sess.scores().clone()

    sess.add_click(scene.cameras[0], (20, 20), positive=False, precomputed_weights=w1, precomputed_pixel_feat=feats[5])
    assert not torch.allclose(sess.scores(), scores_after_first)

    sess.undo()
    assert sess.theta.shape == theta_after_first.shape
    assert torch.allclose(sess.theta, theta_after_first, atol=1e-5)
    assert torch.allclose(sess.scores(), scores_after_first, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_latency_3m_gaussians() -> None:
    N, D = 3_000_000, 64
    device = torch.device("cuda")
    # Minimal GaussianModel without replicating huge SH buffers unnecessarily
    gs = GaussianModel(
        means=torch.zeros((N, 3), dtype=torch.float32, device=device),
        quats=torch.zeros((N, 4), dtype=torch.float32, device=device),
        scales=torch.full((N, 3), 0.1, dtype=torch.float32, device=device),
        opacities=torch.full((N,), 0.8, dtype=torch.float32, device=device),
        sh=torch.zeros((N, 1, 3), dtype=torch.float32, device=device),
    )
    feats = F.normalize(torch.randn((N, D), dtype=torch.float32, device=device), dim=-1)
    K = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    vm = torch.eye(4, dtype=torch.float32); vm[2, 3] = 4.0
    cam = Camera(name="v0", width=32, height=32, K=K, viewmat=vm, image_path="", split="train")
    scene = Scene(name="bench", dataset="toy", cameras=[cam], objects=[], gs_path="")

    sess = InteractiveSession(gs, scene, feats, cfg=InteractCfg(lbfgs_steps=50))
    w = torch.zeros((N,), dtype=torch.float32, device=device)
    w[:20] = 0.05

    latencies_ms: list[float] = []
    # Warmup
    sess.add_click(cam, (16, 16), positive=True, precomputed_weights=w, precomputed_pixel_feat=feats[0])
    _ = sess.scores()
    sess.reset()

    for i in range(10):
        wi = torch.zeros((N,), dtype=torch.float32, device=device)
        wi[i * 20 : i * 20 + 20] = 0.05
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sess.add_click(cam, (16, 16), positive=(i % 2 == 0), precomputed_weights=wi, precomputed_pixel_feat=feats[i * 20])
        _ = sess.scores()
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n[LATENCY 3M GS on {gpu_name}] P50={p50:.2f}ms P95={p95:.2f}ms")
    assert p95 < 100.0, f"Latency P95 {p95:.2f}ms exceeded 100ms on {gpu_name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_kernel_separates_multipart_object() -> None:
    # Two opposite-feature foreground parts (+e0, -e0) vs background (+e1)
    N, D = 60, 8
    gs, scene, feats = _make_dummy_gs_and_scene(N=N, D=D)
    feats[:20, 0] = 1.0     # part A
    feats[20:40, 0] = -1.0  # part B (antipodal to part A: linear hyperplane cannot separate both from 0!)
    feats[40:, 1] = 1.0     # background

    sess = InteractiveSession(gs, scene, feats, cfg=InteractCfg(query_type="hybrid", gamma_f=6.0, gamma_x=0.0))
    w0 = torch.zeros((N,), device="cuda"); w0[0] = 1.0
    w1 = torch.zeros((N,), device="cuda"); w1[20] = 1.0
    w2 = torch.zeros((N,), device="cuda"); w2[40] = 1.0
    sess.add_click(scene.cameras[0], (16, 16), positive=True, precomputed_weights=w0, precomputed_pixel_feat=feats[0])
    sess.add_click(scene.cameras[0], (16, 16), positive=True, precomputed_weights=w1, precomputed_pixel_feat=feats[20])
    sess.add_click(scene.cameras[0], (16, 16), positive=False, precomputed_weights=w2, precomputed_pixel_feat=feats[40])

    sel = sess.selection()
    assert sel[:40].all() and not sel[40:].any()
