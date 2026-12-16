"""InteractiveSession public API and InteractiveMethod protocol."""

from __future__ import annotations

import time
from typing import Protocol

import torch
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
    """Stateful multi-round 3DGS interactive segmentation session.

    Maintains click history, computes ray-level responsibilities, solves the MAP
    logistic model over per-Gaussian features, and renders 2D/3D selections.
    """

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

        self._teacher_cache: dict[str, Tensor] = {}
        self.clicks: list[Click] = []
        self.theta: Tensor = default_theta0(int(self.feats.shape[1]), rho=self.cfg.rho, device=gs.device)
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
        self.theta = default_theta0(int(self.feats.shape[1]), rho=self.cfg.rho, device=self.gs.device)
        self._cached_scores = None

    def add_click(
        self,
        cam: Camera,
        pixel_xy: tuple[int, int],
        positive: bool,
        precomputed_weights: Tensor | None = None,
        precomputed_pixel_feat: Tensor | None = None,
    ) -> None:
        """Record a click, assign responsibilities, and refit ``theta`` via LBFGS."""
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
            precomputed_weights=precomputed_weights,
        )
        self.clicks.append(
            Click(
                cam=cam,
                pixel_xy=(int(pixel_xy[0]), int(pixel_xy[1])),
                positive=bool(positive),
                indices=indices,
                responsibilities=resp,
            )
        )
        self.theta = fit_click_model(
            clicks=self.clicks,
            feats=self.feats,
            rho=self.cfg.rho,
            lam=self.cfg.lam,
            lbfgs_steps=self.cfg.lbfgs_steps,
        )
        self._cached_scores = None

    def undo(self) -> None:
        """Remove the most recent click and refit ``theta`` from ``theta0``."""
        if not self.clicks:
            return
        self.clicks.pop()
        self.theta = fit_click_model(
            clicks=self.clicks,
            feats=self.feats,
            rho=self.cfg.rho,
            lam=self.cfg.lam,
            lbfgs_steps=self.cfg.lbfgs_steps,
        )
        self._cached_scores = None

    def scores(self) -> Tensor:
        """Return per-Gaussian foreground probabilities ``[N]`` in ``[0, 1]``."""
        if self._cached_scores is None:
            self._cached_scores = score_gaussians(self.feats, self.theta)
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
