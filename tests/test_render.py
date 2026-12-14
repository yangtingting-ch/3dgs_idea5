"""GPU rendering test verifying rasterize() matches logged training PSNR."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from ifseg.data import load_scene
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize


@pytest.mark.gpu
def test_render_test_view_psnr() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cache_root = Path(os.environ.get("IFSEG_CACHE", ""))
    metrics_files = sorted((cache_root / "gs").glob("*/*/metrics.json")) if cache_root.is_dir() else []
    if not metrics_files:
        pytest.skip("No reconstructed 3DGS metrics.json found under $IFSEG_CACHE/gs")

    with open(metrics_files[0], "r", encoding="utf-8") as f:
        metrics = json.load(f)

    dataset = metrics["dataset"]
    scene_name = metrics["scene"]
    if dataset == "nvos" and scene_name == "horns":
        scene_name = "horns_center"
    scene = load_scene(dataset, scene_name)
    gs = GaussianModel.load(scene.gs_path, device="cuda")

    test_cam = scene.cameras_by_split("test")[0]
    downscale = int(metrics.get("downscale", 1))
    with torch.no_grad():
        out = rasterize(gs, test_cam, downscale=downscale)

    H, W = out.image.shape[:2]
    with Image.open(test_cam.image_path) as im:
        gt_np = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    gt = torch.from_numpy(gt_np).to("cuda")

    mse = F.mse_loss(out.image.clamp(0.0, 1.0), gt).item()
    psnr = -10.0 * math.log10(max(mse, 1e-10))
    logged_psnr = metrics["test_psnrs"].get(test_cam.name, metrics["test_psnr"])
    assert psnr >= logged_psnr - 0.5, f"Rendered PSNR {psnr:.2f} < logged {logged_psnr:.2f} - 0.5"
