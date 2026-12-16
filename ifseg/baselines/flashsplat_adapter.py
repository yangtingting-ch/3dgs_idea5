"""FlashSplat baseline adapter calling third_party/FlashSplat multi_instance_opt."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import accumulate, scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize


def _load_flashsplat_opt():
    """Load ``multi_instance_opt`` from third_party/FlashSplat/render.py without editing it."""
    repo_render = Path(__file__).resolve().parents[2] / "third_party" / "FlashSplat" / "render.py"
    if not repo_render.exists():
        raise FileNotFoundError(f"FlashSplat repo not found at {repo_render}")
    src = repo_render.read_text(encoding="utf-8")
    # Extract multi_instance_opt cleanly without triggering FlashSplat's diff_gaussian_rasterization imports
    start = src.index("\ndef multi_instance_opt(") + 1
    end = src.index("\ndef id2rgb(")
    ns: dict = {"torch": torch, "tqdm": lambda x, **kw: x}
    exec(src[start:end], ns)
    return ns["multi_instance_opt"]


class FlashSplatBaseline:
    """FlashSplat baseline: SAM2 2D masks from clicks -> FlashSplat multi_instance_opt."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        downscale: int = 2,
        slackness: float = 0.0,
        mask_predictor: Callable[[Camera, list[tuple[int, int]], list[int]], Tensor] | None = None,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.downscale = int(downscale)
        self.slackness = float(slackness)
        self._mask_predictor = mask_predictor
        self._sam_predictor = None
        self._multi_instance_opt = _load_flashsplat_opt()
        self._clicks_by_view: dict[str, tuple[list[tuple[int, int]], list[int]]] = {}
        self._masks_by_view: dict[str, Tensor] = {}
        self._labels = torch.zeros((gs.num_gaussians,), device=gs.device, dtype=torch.float32)

    def setup_seconds(self) -> float:
        return 0.0

    def reset(self, scene: Scene | None = None) -> None:
        if scene is not None:
            self.scene = scene
        self._clicks_by_view.clear()
        self._masks_by_view.clear()
        self._labels.zero_()

    def _get_sam_predictor(self):
        if self._sam_predictor is None:
            from ifseg.teacher.sam2_features import get_sam2_predictor
            self._sam_predictor = get_sam2_predictor()
        return self._sam_predictor

    def _predict_2d_mask(self, cam: Camera, pts: list[tuple[int, int]], lbls: list[int]) -> Tensor:
        if self._mask_predictor is not None:
            return self._mask_predictor(cam, pts, lbls).to(device=self.gs.device, dtype=torch.float32)
        pred = self._get_sam_predictor()
        img = np.asarray(Image.open(cam.image_path).convert("RGB"))
        with torch.inference_mode():
            pred.set_image(img)
            masks, scores, _ = pred.predict(
                point_coords=np.asarray(pts, dtype=np.float32),
                point_labels=np.asarray(lbls, dtype=np.int32),
                multimask_output=True,
            )
        best = int(np.argmax(scores))
        m = torch.from_numpy(masks[best].astype(np.float32)).to(self.gs.device)
        hw = scaled_hw(cam, self.downscale)
        if m.shape != hw:
            m = torch.nn.functional.interpolate(m[None, None], size=hw, mode="nearest")[0, 0]
        return (m > 0.5).to(torch.float32)

    def add_click(self, cam: Camera, pixel_xy: tuple[int, int], positive: bool = True) -> None:
        pts, lbls = self._clicks_by_view.setdefault(cam.name, ([], []))
        pts.append((int(pixel_xy[0]), int(pixel_xy[1])))
        lbls.append(1 if positive else 0)
        self._masks_by_view[cam.name] = self._predict_2d_mask(cam, pts, lbls)

        cam_map = self.scene.camera_map()
        clicked_cams = [cam_map[v] for v in self._masks_by_view]

        fg_w = accumulate(
            self.gs,
            clicked_cams,
            lambda c: self._masks_by_view[c.name][..., None],
            D=1,
            downscale=self.downscale,
            chunk_D=1,
        )[:, 0]
        bg_w = accumulate(
            self.gs,
            clicked_cams,
            lambda c: (1.0 - self._masks_by_view[c.name])[..., None],
            D=1,
            downscale=self.downscale,
            chunk_D=1,
        )[:, 0]

        all_counts = torch.stack([bg_w, fg_w], dim=0)
        opt_out = self._multi_instance_opt(all_counts, slackness=self.slackness)
        # opt_out[1] is binary label for foreground object index 1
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
