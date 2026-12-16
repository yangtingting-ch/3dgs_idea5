"""SAGA-style contrastive 32-D 3DGS feature baseline adapter on gsplat."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize


def _sam2_grid_masks(cam: Camera, downscale: int = 2, grid_n: int = 5) -> Tensor:
    """Generate integer instance-id map ``[H, W]`` on ``cam`` using SAM2 grid prompts."""
    from ifseg.teacher.sam2_features import get_sam2_predictor

    pred = get_sam2_predictor()
    img = np.asarray(Image.open(cam.image_path).convert("RGB"))
    H_orig, W_orig = img.shape[:2]

    xs = np.linspace(W_orig * 0.1, W_orig * 0.9, grid_n)
    ys = np.linspace(H_orig * 0.1, H_orig * 0.9, grid_n)
    pts = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)

    hw = scaled_hw(cam, downscale)
    id_map = torch.zeros(hw, device="cuda", dtype=torch.long)
    cur_id = 1
    with torch.inference_mode():
        pred.set_image(img)
        for pt in pts:
            masks, scores, _ = pred.predict(
                point_coords=pt[None, :],
                point_labels=np.array([1], dtype=np.int32),
                multimask_output=False,
            )
            m = torch.from_numpy(masks[0].astype(np.float32)).to("cuda")
            if m.shape != hw:
                m = F.interpolate(m[None, None], size=hw, mode="nearest")[0, 0]
            mask_b = m > 0.5
            if int(mask_b.sum().item()) > 16:
                id_map[mask_b] = cur_id
                cur_id += 1
    return id_map


def train_saga_features(
    gs: GaussianModel,
    scene: Scene,
    dim: int = 32,
    steps: int = 250,
    downscale: int = 2,
    lr: float = 0.05,
    temp: float = 0.1,
    n_views: int = 12,
    mask_id_fn: Callable[[Camera], Tensor] | None = None,
) -> tuple[Tensor, float]:
    """Train per-Gaussian 32-D contrastive features via gsplat rendering of SAM2 masks."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    train_cams = scene.cameras_by_split("train")
    if len(train_cams) > n_views:
        idx = np.linspace(0, len(train_cams) - 1, n_views, dtype=int)
        train_cams = [train_cams[i] for i in idx]

    id_maps = [
        mask_id_fn(c).to(gs.device) if mask_id_fn is not None else _sam2_grid_masks(c, downscale=downscale)
        for c in train_cams
    ]

    feats_raw = torch.randn((gs.num_gaussians, dim), device=gs.device, dtype=torch.float32) * 0.1
    feats_raw.requires_grad_(True)
    opt = torch.optim.Adam([feats_raw], lr=lr)

    gen = torch.Generator(device=gs.device).manual_seed(0)
    for step in range(steps):
        v_idx = step % len(train_cams)
        cam = train_cams[v_idx]
        ids = id_maps[v_idx]

        f_norm = F.normalize(feats_raw, dim=-1)
        out = rasterize(gs, cam, colors=f_norm, downscale=downscale)
        fmap = F.normalize(out.image, dim=-1)  # [H, W, D]

        valid = ids > 0
        if int(valid.sum().item()) < 32:
            continue
        f_flat = fmap[valid]
        id_flat = ids[valid]
        n_pts = min(512, f_flat.shape[0])
        perm = torch.randperm(f_flat.shape[0], generator=gen, device=gs.device)[:n_pts]
        f_s = f_flat[perm]
        id_s = id_flat[perm]

        sim = (f_s @ f_s.T) / temp
        same = (id_s[:, None] == id_s[None, :]) & (~torch.eye(n_pts, device=gs.device, dtype=torch.bool))
        if not same.any():
            continue
        # InfoNCE-style intra-mask pull / inter-mask push
        sim_masked = sim.masked_fill(torch.eye(n_pts, device=gs.device, dtype=torch.bool), -1e9)
        log_prob = F.log_softmax(sim_masked, dim=-1)
        loss = -(log_prob * same.float()).sum() / same.float().sum().clamp_min(1.0)

        opt.zero_grad()
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    return F.normalize(feats_raw.detach(), dim=-1), float(secs)


class SAGABaseline:
    """SAGA interactive baseline using cosine similarity over contrastive 32-D features."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        feats: Tensor,
        setup_sec: float = 0.0,
        downscale: int = 2,
        sim_threshold: float = 0.5,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.feats = F.normalize(feats.to(device=gs.device, dtype=torch.float32), dim=-1)
        self._setup_sec = float(setup_sec)
        self.downscale = int(downscale)
        self.sim_threshold = float(sim_threshold)
        self.pos_feats: list[Tensor] = []
        self.neg_feats: list[Tensor] = []

    def setup_seconds(self) -> float:
        return self._setup_sec

    def reset(self, scene: Scene | None = None) -> None:
        if scene is not None:
            self.scene = scene
        self.pos_feats.clear()
        self.neg_feats.clear()

    @torch.no_grad()
    def _query_rendered_feat(self, cam: Camera, xy: tuple[int, int]) -> Tensor:
        out = rasterize(self.gs, cam, colors=self.feats, downscale=self.downscale)
        h, w = out.image.shape[:2]
        sx = int(max(0, min(w - 1, round(xy[0] / max(1, self.downscale)))))
        sy = int(max(0, min(h - 1, round(xy[1] / max(1, self.downscale)))))
        return F.normalize(out.image[sy, sx], dim=-1)

    def add_click(self, cam: Camera, pixel_xy: tuple[int, int], positive: bool = True) -> None:
        f = self._query_rendered_feat(cam, pixel_xy)
        if positive:
            self.pos_feats.append(f)
        else:
            self.neg_feats.append(f)

    @torch.no_grad()
    def scores(self) -> Tensor:
        if not self.pos_feats:
            return torch.zeros((self.gs.num_gaussians,), device=self.gs.device, dtype=torch.float32)
        pos_q = F.normalize(torch.stack(self.pos_feats, dim=0).mean(dim=0), dim=-1)
        sim_pos = self.feats @ pos_q
        if self.neg_feats:
            neg_q = F.normalize(torch.stack(self.neg_feats, dim=0).mean(dim=0), dim=-1)
            sim_neg = self.feats @ neg_q
            thresh = torch.clamp(sim_neg, min=self.sim_threshold)
        else:
            thresh = self.sim_threshold
        return torch.sigmoid(10.0 * (sim_pos - thresh))

    @torch.no_grad()
    def selection(self, threshold: float = 0.5) -> Tensor:
        return self.scores() > threshold

    @torch.no_grad()
    def render_mask(self, cam: Camera, downscale: int | None = None, threshold: float = 0.5) -> Tensor:
        ds = self.downscale if downscale is None else int(downscale)
        s = self.scores()[:, None]
        out = rasterize(self.gs, cam, colors=s, downscale=ds)
        return (out.image[..., 0] / out.alpha[..., 0].clamp_min(1e-6)) > threshold
