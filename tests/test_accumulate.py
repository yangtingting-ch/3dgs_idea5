"""Tests for accumulate(), ray_weights(), k-means prototypes, and soft_assign()."""

from __future__ import annotations

import math

import pytest
import torch

from ifseg.data.base import Camera
from ifseg.gs.accumulate import accumulate, ray_weights
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.teacher.prototypes import kmeans_gpu, soft_assign


def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion ``(w, x, y, z)`` to ``[3, 3]`` rotation matrix."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


def _explicit_classic_weights(gs: GaussianModel, cam: Camera) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference Python implementation of gsplat classic termination weights ``w_i(p)``.

    Returns:
        ``(weights [N, H, W], alphas [H, W])`` in float32.
    """
    N = gs.num_gaussians
    H, W = cam.height, cam.width
    device = gs.device

    R_cam = cam.viewmat[:3, :3].to(device=device, dtype=torch.float64)
    t_cam = cam.viewmat[:3, 3].to(device=device, dtype=torch.float64)
    fx = float(cam.K[0, 0].item())
    fy = float(cam.K[1, 1].item())
    cx = float(cam.K[0, 2].item())
    cy = float(cam.K[1, 2].item())

    means_w = gs.means.to(torch.float64)
    quats = gs.quats.to(torch.float64)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    scales = gs.scales.to(torch.float64)
    opacs = gs.opacities.to(torch.float64)

    # Project Gaussians to camera & 2D image plane (matching ProjectionEWA3DGSFused.cu)
    means_c = (means_w @ R_cam.T) + t_cam[None]  # [N, 3]
    R_gs = _quat_to_rotmat(quats)  # [N, 3, 3]
    cov_w = R_gs @ torch.diag_embed(scales ** 2) @ R_gs.transpose(-1, -2)
    cov_c = R_cam[None] @ cov_w @ R_cam.T[None]

    z = means_c[:, 2]
    x = means_c[:, 0]
    y = means_c[:, 1]
    u = fx * (x / z) + cx
    v = fy * (y / z) + cy

    J = torch.zeros((N, 2, 3), device=device, dtype=torch.float64)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * x / (z * z)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * y / (z * z)

    cov2d = J @ cov_c @ J.transpose(-1, -2)
    # add_blur(eps2d=0.3)
    cov2d[:, 0, 0] += 0.3
    cov2d[:, 1, 1] += 0.3

    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]
    conic = torch.linalg.inv(cov2d)  # [N, 2, 2]

    alpha_thresh = 1.0 / 255.0
    valid = (z > 0.01) & (det > 0.0) & (opacs >= alpha_thresh)
    order = torch.argsort(z)

    # Precompute tight bounding boxes matching ProjectionEWA3DGSFused.cu
    ext = torch.minimum(
        torch.full_like(opacs, 3.33),
        torch.sqrt(2.0 * torch.log((opacs / alpha_thresh).clamp_min(1.0))),
    )
    rx = torch.ceil(ext * torch.sqrt(cov2d[:, 0, 0].clamp_min(0.0)))
    ry = torch.ceil(ext * torch.sqrt(cov2d[:, 1, 1].clamp_min(0.0)))

    weights = torch.zeros((N, H, W), device=device, dtype=torch.float32)
    alpha_map = torch.zeros((H, W), device=device, dtype=torch.float32)

    order_cpu = order.tolist()
    u_l = u.tolist()
    v_l = v.tolist()
    rx_l = rx.tolist()
    ry_l = ry.tolist()
    valid_l = valid.tolist()
    opac_l = opacs.tolist()
    c00 = conic[:, 0, 0].tolist()
    c01 = conic[:, 0, 1].tolist()
    c11 = conic[:, 1, 1].tolist()

    for py in range(H):
        fy_pix = py + 0.5
        for px in range(W):
            fx_pix = px + 0.5
            T = 1.0
            for i in order_cpu:
                if not valid_l[i]:
                    continue
                if rx_l[i] <= 0.0 and ry_l[i] <= 0.0:
                    continue
                if u_l[i] + rx_l[i] <= 0 or u_l[i] - rx_l[i] >= W or v_l[i] + ry_l[i] <= 0 or v_l[i] - ry_l[i] >= H:
                    continue
                dx = fx_pix - u_l[i]
                dy = fy_pix - v_l[i]
                # Tile bounding box check
                if abs(dx) > rx_l[i] + 16.0 or abs(dy) > ry_l[i] + 16.0:
                    continue
                sigma = 0.5 * (c00[i] * dx * dx + 2.0 * c01[i] * dx * dy + c11[i] * dy * dy)
                if sigma < 0.0:
                    continue
                alpha = min(0.999, opac_l[i] * math.exp(-sigma))
                if alpha < alpha_thresh:
                    continue
                next_T = T * (1.0 - alpha)
                if next_T <= 1e-4:
                    break
                weights[i, py, px] = float(alpha * T)
                T = next_T
            alpha_map[py, px] = float(1.0 - T)

    return weights, alpha_map


def _make_toy_scene(n_gaussians: int = 50, size: int = 32, seed: int = 42) -> tuple[GaussianModel, Camera]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    means = torch.empty((n_gaussians, 3), device="cuda").uniform_(-0.7, 0.7, generator=g)
    means[:, 2] = torch.empty((n_gaussians,), device="cuda").uniform_(2.0, 5.0, generator=g)
    quats = torch.randn((n_gaussians, 4), device="cuda", generator=g)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    scales = torch.empty((n_gaussians, 3), device="cuda").uniform_(0.08, 0.22, generator=g)
    opacities = torch.empty((n_gaussians,), device="cuda").uniform_(0.2, 0.85, generator=g)
    sh = torch.zeros((n_gaussians, 1, 3), device="cuda")

    gs = GaussianModel(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh)
    K = torch.tensor(
        [[float(size), 0.0, size / 2.0], [0.0, float(size), size / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    cam = Camera(
        name="toy_0",
        K=K,
        viewmat=torch.eye(4, dtype=torch.float32),
        width=size,
        height=size,
        image_path="",
        split="train",
    )
    return gs, cam


@pytest.mark.gpu
def test_accumulate_matches_explicit_classic_weights() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    gs, cam = _make_toy_scene(n_gaussians=50, size=32, seed=7)
    gen = torch.Generator(device="cuda").manual_seed(123)
    D = 8
    g_map = torch.randn((cam.height, cam.width, D), device="cuda", generator=gen)

    w_ref, alpha_ref = _explicit_classic_weights(gs, cam)
    expected = torch.einsum("nhw,hwd->nd", w_ref, g_map)
    got = accumulate(gs, [cam], lambda _c: g_map, D=D, downscale=1)

    max_err = (got - expected).abs().max().item()
    assert max_err < 1e-4, f"accumulate max abs error {max_err:.2e} >= 1e-4"

    # Also check alpha agreement
    out = rasterize(gs, cam, colors=torch.zeros((gs.num_gaussians, 1), device="cuda"))
    assert (out.alpha[..., 0] - alpha_ref).abs().max().item() < 1e-4


@pytest.mark.gpu
def test_accumulate_ones_equals_alpha_sum() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    gs, cam1 = _make_toy_scene(n_gaussians=50, size=32, seed=11)
    cam2 = Camera(
        name="toy_1",
        K=cam1.K.clone(),
        viewmat=torch.tensor(
            [[1, 0, 0, 0.2], [0, 1, 0, -0.1], [0, 0, 1, 0.1], [0, 0, 0, 1]],
            dtype=torch.float32,
        ),
        width=32,
        height=32,
        image_path="",
        split="train",
    )
    cams = [cam1, cam2]
    W_i = accumulate(
        gs,
        cams,
        lambda c: torch.ones((c.height, c.width, 1), device="cuda", dtype=torch.float32),
        D=1,
    )
    alpha_sum = 0.0
    dummy = torch.zeros((gs.num_gaussians, 1), device="cuda")
    for c in cams:
        alpha_sum += rasterize(gs, c, colors=dummy).alpha.sum().item()

    assert abs(W_i.sum().item() - alpha_sum) < 1e-3


@pytest.mark.gpu
def test_ray_weights_sums_to_alpha() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    gs, cam = _make_toy_scene(n_gaussians=50, size=32, seed=19)
    dummy = torch.zeros((gs.num_gaussians, 1), device="cuda")
    full_alpha = rasterize(gs, cam, colors=dummy).alpha[..., 0]

    for px, py in [(16, 16), (8, 22), (25, 11)]:
        w = ray_weights(gs, cam, (px, py))
        assert w.shape == (gs.num_gaussians,)
        assert (w >= 0).all()
        assert abs(w.sum().item() - full_alpha[py, px].item()) < 1e-5


def test_soft_assign_and_kmeans_recover_centers() -> None:
    # 1. soft_assign rows sum to 1
    F_map = torch.randn((16, 20, 64))
    protos = torch.randn((12, 64))
    pi = soft_assign(F_map, protos, beta=20.0)
    assert pi.shape == (16, 20, 12)
    assert (pi >= 0).all()
    assert torch.allclose(pi.sum(dim=-1), torch.ones((16, 20)), atol=1e-5)

    # 2. kmeans_gpu recovers well-separated unit-norm cluster centers
    torch.manual_seed(0)
    K, D = 8, 16
    true_centers = torch.linalg.qr(torch.randn(D, K))[0].T  # [K, D], orthonormal
    pts = []
    for k in range(K):
        noise = 0.02 * torch.randn((200, D))
        pts.append(torch.nn.functional.normalize(true_centers[k : k + 1] + noise, dim=-1))
    X = torch.cat(pts, dim=0)
    est = kmeans_gpu(X, K=K, n_iters=25, seed=0, normalize_centers=True)
    sim = (est.cpu() @ true_centers.T).max(dim=1).values
    assert (sim > 0.995).all(), f"Recovered center cosine similarities too low: {sim}"
