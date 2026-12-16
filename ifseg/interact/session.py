"""InteractiveSession public API and InteractiveMethod protocol."""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.config import InteractCfg
from ifseg.data.base import Camera, Scene
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.interact.clicks import Click, click_feature, ray_responsibilities
from ifseg.interact.model import default_theta0, fit_click_model, score_gaussians


class InteractiveMethod(Protocol):
    """Unified protocol implemented by our method and all interactive baselines."""

    def reset(self, scene: Scene) -> None: ...
    def add_click(self, cam: Camera, pixel_xy: tuple[int, int], positive: bool) -> None: ...
    def render_mask(self, cam: Camera) -> Tensor: ...
    def setup_seconds(self) -> float: ...


class InteractiveSession:
    """Stateful multi-round 3DGS interactive segmentation session."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        feats: Tensor,
        cfg: InteractCfg | None = None,
        mode: str = "continuous",
        protos: Tensor | None = None,
        beta: float = 20.0,
        feat_source: str | None = None,
        credit: str | None = None,
        teacher_dir: str | None = None,
        downscale: int = 1,
        setup_time: float = 0.0,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.feats = feats.to(device=gs.device, dtype=torch.float32)
        self.cfg = cfg if cfg is not None else InteractCfg()
        self.mode = mode
        self.protos = protos.to(device=gs.device, dtype=torch.float32) if protos is not None else None
        self.beta = float(beta)
        self.feat_source = feat_source if feat_source is not None else self.cfg.feat_source
        self.credit = credit if credit is not None else self.cfg.credit
        self.teacher_dir = teacher_dir
        self.downscale = int(downscale)
        self._setup_seconds = float(setup_time)

        # Normalize spatial kernel bandwidth by median scene radius^2
        if float(self.cfg.gamma_x) > 0.0 and gs.num_gaussians > 0:
            center = gs.means.median(dim=0).values
            med_r = float(torch.quantile((gs.means - center).norm(dim=-1), 0.5).item())
            self._gamma_x_norm = float(self.cfg.gamma_x) / max(med_r ** 2, 1e-4)
        else:
            self._gamma_x_norm = 0.0

        self._teacher_cache: dict[str, Tensor] = {}
        self.clicks: list[Click] = []
        base_dim = 0 if self.cfg.query_type == "kernel" else int(self.feats.shape[1])
        self.theta: Tensor = default_theta0(base_dim, rho=self.cfg.rho, device=gs.device)
        self._cached_scores: Tensor | None = None

    def setup_seconds(self) -> float:
        """Return preprocessing wall-clock time in seconds."""
        return self._setup_seconds

    def reset(self, scene: Scene | None = None) -> None:
        """Clear click history and reset parameters to prior ``theta0``."""
        if scene is not None and scene is not self.scene:
            self.scene = scene
            self._teacher_cache.clear()
        self.clicks.clear()
        base_dim = 0 if self.cfg.query_type == "kernel" else int(self.feats.shape[1])
        self.theta = default_theta0(base_dim, rho=self.cfg.rho, device=self.gs.device)
        self._cached_scores = None

    def _refit(self) -> None:
        self.theta = fit_click_model(
            clicks=self.clicks,
            feats=self.feats,
            means=self.gs.means,
            query_type=self.cfg.query_type,
            gamma_f=self.cfg.gamma_f,
            gamma_x_norm=self._gamma_x_norm,
            rho=self.cfg.rho,
            lam=self.cfg.lam,
            lbfgs_steps=self.cfg.lbfgs_steps,
        )
        self._cached_scores = None

    def add_click(
        self,
        cam: Camera,
        pixel_xy: tuple[int, int],
        positive: bool,
        precomputed_weights: Tensor | None = None,
        precomputed_pixel_feat: Tensor | None = None,
    ) -> None:
        """Record a click, assign responsibilities, compute center, and refit ``theta``."""
        pf = (
            precomputed_pixel_feat.to(device=self.gs.device, dtype=torch.float32)
            if precomputed_pixel_feat is not None
            else click_feature(
                gs=self.gs,
                scene=self.scene,
                cam=cam,
                pixel_xy=pixel_xy,
                feats=self.feats,
                mode=self.mode,
                feat_source=self.feat_source,
                protos=self.protos,
                beta=self.beta,
                crop_size=self.cfg.crop,
                teacher_dir=self.teacher_dir,
                teacher_cache=self._teacher_cache,
            )
        )
        indices, resp = ray_responsibilities(
            gs=self.gs,
            cam=cam,
            pixel_xy=pixel_xy,
            feats=self.feats,
            pixel_feat=pf,
            mode=self.mode,
            credit=self.credit,
            kappa=self.cfg.kappa,
            crop_size=self.cfg.crop,
            min_ray_weight=self.cfg.min_ray_weight,
            use_topk=self.cfg.use_topk_ray,
            precomputed_weights=precomputed_weights,
        )
        c_k = (resp[:, None] * self.feats[indices]).sum(dim=0)
        if self.mode == "continuous":
            c_k = F.normalize(c_k, dim=-1, eps=1e-8)
        x_k = (resp[:, None] * self.gs.means[indices]).sum(dim=0)

        self.clicks.append(
            Click(
                cam=cam,
                pixel_xy=(int(pixel_xy[0]), int(pixel_xy[1])),
                positive=bool(positive),
                indices=indices,
                responsibilities=resp,
                center_feat=c_k,
                center_pos=x_k,
            )
        )
        self._refit()

    def undo(self) -> None:
        """Remove the most recent click and refit ``theta`` from ``theta0``."""
        if not self.clicks:
            return
        self.clicks.pop()
        self._refit()

    def scores(self) -> Tensor:
        """Return per-Gaussian foreground probabilities ``[N]`` in ``[0, 1]``."""
        if self._cached_scores is None:
            self._cached_scores = score_gaussians(
                feats=self.feats,
                theta=self.theta,
                means=self.gs.means,
                clicks=self.clicks,
                query_type=self.cfg.query_type,
                gamma_f=self.cfg.gamma_f,
                gamma_x_norm=self._gamma_x_norm,
            )
        return self._cached_scores

    def selection(self, threshold: float = 0.5) -> Tensor:
        """Return boolean 3D Gaussian selection mask ``scores() > threshold``."""
        return self.scores() > float(threshold)

    @torch.no_grad()
    def render_mask(self, cam: Camera, downscale: int | None = None) -> Tensor:
        """Render 2D boolean object mask ``R_s / max(alpha, 1e-6) > 0.5``."""
        ds = self.downscale if downscale is None else int(downscale)
        s = self.scores()[:, None]
        out = rasterize(self.gs, cam, colors=s, downscale=ds)
        return (out.image[..., 0] / out.alpha[..., 0].clamp_min(1e-6)) > 0.5
