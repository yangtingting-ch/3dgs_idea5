"""Unit tests for Task 7 special-case equivalences (LUDVIG, FlashSplat, B3-Seg)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel
from ifseg.lift.special_cases import (
    verify_b3seg_special_case,
    verify_flashsplat_special_case,
    verify_ludvig_special_case,
)


def _make_opaque_toy_scene(n_cams: int = 4) -> tuple[GaussianModel, Scene]:
    device = torch.device("cuda")
    # Two foreground Gaussians + one large opaque background Gaussian so alpha_p ~= 1
    means = torch.tensor(
        [[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 1.5]],
        dtype=torch.float32,
        device=device,
    )
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=torch.float32, device=device)
    scales = torch.tensor(
        [[0.2, 0.2, 0.2], [0.2, 0.2, 0.2], [5.0, 5.0, 0.5]],
        dtype=torch.float32,
        device=device,
    )
    opacities = torch.tensor([0.9, 0.9, 0.999], dtype=torch.float32, device=device)
    sh = torch.zeros((3, 1, 3), dtype=torch.float32, device=device)
    gs = GaussianModel(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh)

    K = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    cams: list[Camera] = []
    for i in range(n_cams):
        vm = torch.eye(4, dtype=torch.float32)
        vm[0, 3] = 0.05 * (i - 1.5)
        vm[2, 3] = 3.0
        cams.append(Camera(name=f"v{i}", width=32, height=32, K=K, viewmat=vm, image_path="", split="train"))
    scene = Scene(name="toy", dataset="toy", cameras=cams, objects=[], gs_path="")
    return gs, scene


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_special_cases_ludvig_flashsplat_b3seg() -> None:
    gs, scene = _make_opaque_toy_scene()
    M = 4
    protos = torch.eye(M, device="cuda", dtype=torch.float32)

    def _pi_fn(cam: Camera) -> torch.Tensor:
        pi = torch.zeros((cam.height, cam.width, M), device="cuda", dtype=torch.float32)
        pi[:, : cam.width // 2, 0] = 0.8
        pi[:, : cam.width // 2, 1] = 0.2
        pi[:, cam.width // 2 :, 2] = 0.7
        pi[:, cam.width // 2 :, 3] = 0.3
        return pi

    rep_lud = verify_ludvig_special_case(gs, scene, protos=protos, downscale=1, pi_fn=_pi_fn)
    assert rep_lud.pearson_r > 0.999
    assert rep_lud.max_diff < 1e-3

    def _mask_fn(cam: Camera) -> torch.Tensor:
        m = torch.zeros((cam.height, cam.width), device="cuda", dtype=torch.float32)
        m[:, : cam.width // 2] = 1.0
        return m

    rep_fs = verify_flashsplat_special_case(gs, scene, mask_fn=_mask_fn, downscale=1)
    assert rep_fs.pearson_r > 0.999
    assert rep_fs.mask_iou > 0.99

    rep_b3 = verify_b3seg_special_case(gs, scene, mask_fn=_mask_fn, alpha0=1.0, beta0=1.0, downscale=1)
    assert rep_b3.pearson_r > 0.999
    assert rep_b3.max_diff < 1e-3
