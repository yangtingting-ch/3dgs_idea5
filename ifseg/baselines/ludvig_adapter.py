"""Official LUDVIG-style baseline adapter (weighted-average lifting + cosine query)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.teacher.sam2_features import default_teacher_dir, load_features


class LUDVIGBaseline:
    """LUDVIG interactive baseline using cosine similarity over lifted continuous features."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        feats: Tensor,
        setup_sec: float = 0.0,
        downscale: int = 2,
        teacher_dir: str | None = None,
        sim_threshold: float = 0.5,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.feats = F.normalize(feats.to(device=gs.device, dtype=torch.float32), dim=-1)
        self._setup_sec = float(setup_sec)
        self.downscale = int(downscale)
        self.teacher_dir = teacher_dir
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

    def _query_pixel_feat(self, cam: Camera, xy: tuple[int, int]) -> Tensor:
        tdir = self.teacher_dir or str(default_teacher_dir(self.scene.dataset, self.scene.name))
        hw = scaled_hw(cam, self.downscale)
        fmap = load_features(self.scene, cam, hw, out_dir=tdir).to(self.gs.device)
        sx = int(max(0, min(hw[1] - 1, round(xy[0] / max(1, self.downscale)))))
        sy = int(max(0, min(hw[0] - 1, round(xy[1] / max(1, self.downscale)))))
        return F.normalize(fmap[sy, sx].to(torch.float32), dim=-1)

    def add_click(
        self,
        cam: Camera,
        pixel_xy: tuple[int, int],
        positive: bool = True,
        pixel_feat: Tensor | None = None,
    ) -> None:
        f = self._query_pixel_feat(cam, pixel_xy) if pixel_feat is None else F.normalize(pixel_feat.to(self.gs.device), dim=-1)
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
