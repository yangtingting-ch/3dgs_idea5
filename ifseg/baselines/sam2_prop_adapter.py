"""SAM2 multi-view video propagation + FlashSplat lifting strong baseline (Plan B B2)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from ifseg.baselines.flashsplat_adapter import _load_flashsplat_opt
from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import accumulate, scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize

_SAM2_VIDEO_PREDICTOR = None


def get_sam2_video_predictor(device: str = "cuda"):
    """Lazily construct and cache the SAM2 video predictor singleton."""
    global _SAM2_VIDEO_PREDICTOR
    if _SAM2_VIDEO_PREDICTOR is not None:
        return _SAM2_VIDEO_PREDICTOR
    from sam2.build_sam import build_sam2_video_predictor

    cache_root = Path(os.environ["IFSEG_CACHE"])
    ckpt_path = cache_root / "checkpoints" / "sam2.1_hiera_large.pt"
    _SAM2_VIDEO_PREDICTOR = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml", str(ckpt_path), device=device
    )
    return _SAM2_VIDEO_PREDICTOR


class SAM2PropBaseline:
    """Strong 2D-to-3D baseline: SAM2 video propagation across train views -> FlashSplat lift."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        downscale: int = 2,
        max_frames: int = 30,
        slackness: float = 0.0,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.downscale = int(downscale)
        self.max_frames = int(max_frames)
        self.slackness = float(slackness)
        self._multi_instance_opt = _load_flashsplat_opt()

        self._frame_cams: list[Camera] = []
        self._cam_to_fidx: dict[str, int] = {}
        self._frame_dir: Path | None = None
        self._state = None
        self._clicks_by_cam: dict[str, tuple[list[tuple[float, float]], list[int]]] = {}
        self._labels = torch.zeros((gs.num_gaussians,), device=gs.device, dtype=torch.float32)

    def setup_seconds(self) -> float:
        return 0.0

    def _prepare_frames(self) -> None:
        train_cams = list(self.scene.cameras_by_split("train"))
        if len(train_cams) > self.max_frames:
            idx = np.linspace(0, len(train_cams) - 1, self.max_frames, dtype=int)
            selected = [train_cams[i] for i in idx]
        else:
            selected = list(train_cams)

        cam_map = self.scene.camera_map()
        sel_names = {c.name for c in selected}
        for cname in sorted(self._clicks_by_cam.keys()):
            if cname not in sel_names and cname in cam_map:
                selected.append(cam_map[cname])
                sel_names.add(cname)

        if self._state is not None and [c.name for c in selected] == [c.name for c in self._frame_cams]:
            return

        self._frame_cams = selected
        self._cam_to_fidx = {c.name: i for i, c in enumerate(self._frame_cams)}

        cache_root = Path(os.environ.get("IFSEG_CACHE", "/tmp/ifseg_cache"))
        sig = f"n{len(selected)}_{abs(hash(tuple(c.name for c in selected))) % 100000}"
        fdir = cache_root / "sam2_video_frames" / self.scene.dataset / f"{self.scene.name}_{sig}"
        fdir.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(self._frame_cams):
            dst = fdir / f"{i:05d}.jpg"
            if not dst.exists():
                im = Image.open(c.image_path).convert("RGB")
                if c.width > 1200:
                    im = im.resize((c.width // 2, c.height // 2), Image.BILINEAR)
                im.save(dst, quality=90)
        self._frame_dir = fdir

        pred = get_sam2_video_predictor()
        with torch.inference_mode():
            self._state = pred.init_state(video_path=str(fdir))

    def reset(self, scene: Scene | None = None) -> None:
        if scene is not None:
            self.scene = scene
        self._clicks_by_cam.clear()
        self._labels.zero_()
        if self._state is not None:
            pred = get_sam2_video_predictor()
            pred.reset_state(self._state)

    def add_click(self, cam: Camera, pixel_xy: tuple[int, int], positive: bool = True) -> None:
        scale = 0.5 if cam.width > 1200 else 1.0
        pts, lbls = self._clicks_by_cam.setdefault(cam.name, ([], []))
        pts.append((float(pixel_xy[0]) * scale, float(pixel_xy[1]) * scale))
        lbls.append(1 if positive else 0)

        self._prepare_frames()
        anchor_fidx = self._cam_to_fidx[cam.name]

        pred = get_sam2_video_predictor()
        with torch.inference_mode():
            pred.reset_state(self._state)
            for cname, (f_pts, f_lbls) in self._clicks_by_cam.items():
                fi = self._cam_to_fidx[cname]
                pred.add_new_points_or_box(
                    inference_state=self._state,
                    frame_idx=fi,
                    obj_id=1,
                    points=np.asarray(f_pts, dtype=np.float32),
                    labels=np.asarray(f_lbls, dtype=np.int32),
                )

            masks_by_fidx: dict[int, Tensor] = {}
            for reverse in (False, True):
                for out_fidx, _obj_ids, out_logits in pred.propagate_in_video(
                    self._state, start_frame_idx=anchor_fidx, reverse=reverse
                ):
                    m = (out_logits[0, 0] > 0.0).to(dtype=torch.float32)
                    c = self._frame_cams[out_fidx]
                    hw = scaled_hw(c, self.downscale)
                    if m.shape != hw:
                        m = F.interpolate(m[None, None], size=hw, mode="nearest")[0, 0]
                    masks_by_fidx[out_fidx] = m.detach().cpu()

        # Convert inference tensors to normal autograd-compatible CUDA tensors outside inference_mode
        masks_cuda = {k: v.to(device=self.gs.device, dtype=torch.float32).clone() for k, v in masks_by_fidx.items()}
        valid_cams = [self._frame_cams[i] for i in sorted(masks_cuda.keys())]
        fg_w = accumulate(
            self.gs,
            valid_cams,
            lambda c: masks_cuda[self._cam_to_fidx[c.name]][..., None],
            D=1,
            downscale=self.downscale,
            chunk_D=1,
        )[:, 0]
        bg_w = accumulate(
            self.gs,
            valid_cams,
            lambda c: (1.0 - masks_cuda[self._cam_to_fidx[c.name]])[..., None],
            D=1,
            downscale=self.downscale,
            chunk_D=1,
        )[:, 0]

        all_counts = torch.stack([bg_w, fg_w], dim=0)
        opt_out = self._multi_instance_opt(all_counts, slackness=self.slackness)
        self._labels = opt_out[1].to(dtype=torch.float32)

    @torch.no_grad()
    def scores(self) -> Tensor:
        return self._labels

    @torch.no_grad()
    def selection(self, threshold: float = 0.5) -> Tensor:
        return self._labels > threshold

    @torch.no_grad()
    def render_mask(self, cam: Camera, downscale: int | None = None, threshold: float = 0.5) -> Tensor:
        ds = self.downscale if downscale is None else int(downscale)
        out = rasterize(self.gs, cam, colors=self._labels[:, None], downscale=ds)
        return (out.image[..., 0] / out.alpha[..., 0].clamp_min(1e-6)) > threshold
