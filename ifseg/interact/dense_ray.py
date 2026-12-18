"""B3 Method: Dense 2D Mask Evidence with Ray-Level Likelihood Attribution + 3D MAP Prior."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from ifseg.cuda.topk import topk_weights
from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.teacher.sam2_features import default_teacher_dir, get_sam2_predictor, load_features


@dataclass
class DenseRayCfg:
    """Hyperparameters for :class:`DenseRaySession` (tuned strictly on dev split)."""

    kappa: float = 5.0                # Ray feature-consistency temperature (0 = pure w_i voting)
    topk: int = 16                    # Top-K Gaussians per ray
    prior_strength: float = 2.0       # Conjugate prior weight alpha_prior blending s_i(theta) with ray evidence
    use_semantic_prior: bool = True   # Enable 3D semantic-spatial MAP generalization to unseen views
    use_spatial_feats: bool = True    # Append normalized 3D coordinates to semantic features for MAP
    spatial_scale: float = 0.5        # Relative scale of 3D coordinates in MAP features
    lam: float = 1e-2                 # L2 regularization for 3D MAP logistic solver
    newton_steps: int = 12            # GPU Newton / Fisher-scoring steps for MAP
    click_boost: float = 5.0          # Extra ray evidence weight at exact clicked pixels
    mask_temp: float = 2.0            # Temperature for SAM2 mask logits -> soft probability in [0, 1]
    neg_patch_radius: int = 8         # Local background radius for negative-only views


class DenseRaySession:
    """Interactive 3DGS segmentation via dense ray-attributed 2D mask evidence + 3D MAP prior."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        feats: Tensor,
        cfg: DenseRayCfg | None = None,
        downscale: int = 2,
        teacher_dir: str | None = None,
        setup_sec: float = 0.0,
        mask_predictor: Callable[[Camera, list[tuple[int, int]], list[int]], tuple[Tensor, float]] | None = None,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.feats = F.normalize(feats.to(device=gs.device, dtype=torch.float32), dim=-1)
        self.cfg = cfg if cfg is not None else DenseRayCfg()
        self.downscale = int(downscale)
        self.teacher_dir = teacher_dir or str(default_teacher_dir(scene.dataset, scene.name))
        self._setup_sec = float(setup_sec)
        self._mask_predictor = mask_predictor

        # Precompute 3D MAP design matrix X: [N, D (+ 3) + 1]
        means = gs.means.to(device=gs.device, dtype=torch.float32)
        self._xyz_mean = means.mean(dim=0, keepdim=True)
        self._xyz_std = means.std(dim=0, keepdim=True).clamp_min(1e-3)
        if self.cfg.use_spatial_feats:
            xyz_n = ((means - self._xyz_mean) / self._xyz_std) * self.cfg.spatial_scale
            self._X = torch.cat([self.feats, xyz_n, torch.ones((gs.num_gaussians, 1), device=gs.device)], dim=-1)
        else:
            self._X = torch.cat([self.feats, torch.ones((gs.num_gaussians, 1), device=gs.device)], dim=-1)

        # Per-session caches & state
        self._sam_embed_cam: str | None = None
        self._view_topk_cache: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
        self._clicks_by_view: dict[str, tuple[list[tuple[int, int]], list[int]]] = {}
        self._view_evidence: dict[str, tuple[Tensor, Tensor]] = {}
        self._scores = torch.zeros((gs.num_gaussians,), device=gs.device, dtype=torch.float32)
        self._theta = torch.zeros((self._X.shape[1],), device=gs.device, dtype=torch.float32)

    def setup_seconds(self) -> float:
        return self._setup_sec

    def reset(self, scene: Scene | None = None) -> None:
        if scene is not None:
            self.scene = scene
        self._clicks_by_view.clear()
        self._view_evidence.clear()
        self._scores.zero_()
        self._theta.zero_()

    def _get_view_ray_data(self, cam: Camera) -> tuple[Tensor, Tensor, Tensor]:
        """Return cached ``(indices [H,W,K], weights [H,W,K], feat_map [H,W,D])`` on CUDA."""
        if cam.name in self._view_topk_cache:
            return self._view_topk_cache[cam.name]
        tk = topk_weights(self.gs, cam, K=self.cfg.topk, downscale=self.downscale)
        ids = tk.ids.to(dtype=torch.long)
        ws = tk.ws.to(dtype=torch.float32)
        hw = ids.shape[:2]
        fmap = load_features(self.scene, cam, hw, out_dir=self.teacher_dir).to(
            device=self.gs.device, dtype=torch.float32
        )
        fmap = F.normalize(fmap, dim=-1)
        self._view_topk_cache[cam.name] = (ids, ws, fmap)
        return ids, ws, fmap

    def _predict_soft_mask(
        self, cam: Camera, pts: list[tuple[int, int]], lbls: list[int]
    ) -> tuple[Tensor, Tensor, float]:
        """Return ``(prob_fg [H,W], valid_mask [H,W], confidence)`` at ``scaled_hw(cam, downscale)``."""
        hw = scaled_hw(cam, self.downscale)
        device = self.gs.device
        if self._mask_predictor is not None:
            prob, conf = self._mask_predictor(cam, pts, lbls)
            prob = prob.to(device=device, dtype=torch.float32)
            return prob, torch.ones_like(prob), float(conf)

        # On subsequent views (when 3D state already exists), condition SAM2 with the
        # current 3D projected mask + high-confidence anchor point so SAM2 refines the
        # whole object instead of collapsing to a single clicked subpart.
        has_3d = len(self._view_evidence) > 0 and float(self._scores.max().item()) > 0.5
        prompt_pts = list(pts)
        prompt_lbls = list(lbls)
        mask_input = None

        if has_3d:
            cur_3d = self.render_mask(cam, downscale=self.downscale)
            if int(cur_3d.sum().item()) >= 16:
                # Build 256x256 SAM2 low-res logit mask input from current 3D projection
                cur_low = F.interpolate(
                    cur_3d[None, None].float(), size=(256, 256), mode="bilinear", align_corners=False
                )[0, 0]
                mask_input = ((cur_low * 2.0 - 1.0) * 4.0).cpu().numpy()[None, :, :]
                # If this view only has negative clicks so far, add one interior positive anchor
                # from the 3D projection so SAM2 preserves the object while cutting out the FP.
                if not any(l == 1 for l in prompt_lbls):
                    ys, xs = torch.where(cur_3d)
                    cy = float(ys.float().mean().item()) * self.downscale
                    cx = float(xs.float().mean().item()) * self.downscale
                    prompt_pts.append((int(cx), int(cy)))
                    prompt_lbls.append(1)

        # Fallback if still no positive point at all
        if not any(l == 1 for l in prompt_lbls):
            prob = torch.zeros(hw, device=device, dtype=torch.float32)
            valid = torch.zeros(hw, device=device, dtype=torch.float32)
            r = self.cfg.neg_patch_radius
            for (x, y) in pts:
                sx = int(max(0, min(hw[1] - 1, round(x / max(1, self.downscale)))))
                sy = int(max(0, min(hw[0] - 1, round(y / max(1, self.downscale)))))
                valid[max(0, sy - r) : min(hw[0], sy + r + 1), max(0, sx - r) : min(hw[1], sx + r + 1)] = 1.0
            return prob, valid, 1.0

        pred = get_sam2_predictor()
        with torch.inference_mode():
            if self._sam_embed_cam != cam.name:
                img = np.asarray(Image.open(cam.image_path).convert("RGB"))
                pred.set_image(img)
                self._sam_embed_cam = cam.name
            masks, scores, low_res_logits = pred.predict(
                point_coords=np.asarray(prompt_pts, dtype=np.float32),
                point_labels=np.asarray(prompt_lbls, dtype=np.int32),
                mask_input=mask_input,
                multimask_output=(mask_input is None),
            )
        best = int(np.argmax(scores))
        if has_3d and masks.shape[0] > 1:
            cur_3d = self.render_mask(cam, downscale=self.downscale).float()
            best_score = -1.0
            for mi in range(masks.shape[0]):
                m_t = torch.from_numpy(masks[mi].astype(np.float32)).to(device=device)
                if m_t.shape != hw:
                    m_t = F.interpolate(m_t[None, None], size=hw, mode="nearest")[0, 0]
                inter = float(((m_t > 0.5) & (cur_3d > 0.5)).sum().item())
                union = float(((m_t > 0.5) | (cur_3d > 0.5)).sum().item())
                iou_3d = inter / max(union, 1.0)
                comb = 0.5 * iou_3d + 0.5 * float(np.clip(scores[mi], 0.0, 1.0))
                if comb > best_score:
                    best_score = comb
                    best = mi
        conf = float(np.clip(scores[best], 0.1, 1.0))
        logits_t = torch.from_numpy(low_res_logits[best].astype(np.float32)).to(device=device)
        prob_low = torch.sigmoid(logits_t / max(self.cfg.mask_temp, 1e-3))
        prob = F.interpolate(prob_low[None, None], size=hw, mode="bilinear", align_corners=False)[0, 0]
        return prob.clamp(0.0, 1.0), torch.ones_like(prob), conf

    @torch.no_grad()
    def _compute_view_ray_evidence(
        self,
        cam: Camera,
        pts: list[tuple[int, int]],
        lbls: list[int],
    ) -> tuple[Tensor, Tensor]:
        """Attribute 2D soft mask evidence along every ray using Top-K weights & feature consistency."""
        device = self.gs.device
        N = self.gs.num_gaussians
        prob, valid, conf = self._predict_soft_mask(cam, pts, lbls)
        indices, weights, fmap = self._get_view_ray_data(cam)  # [H, W, K], [H, W, K], [H, W, D]
        H, W, K = indices.shape

        # Flatten active pixels to keep memory small and speed high
        idx_flat = indices.reshape(-1, K)          # [P, K]
        w_flat = weights.reshape(-1, K)            # [P, K]
        f_pix = fmap.reshape(-1, fmap.shape[-1])   # [P, D]
        p_flat = prob.reshape(-1)                  # [P]
        v_flat = valid.reshape(-1)                 # [P]

        active_pix = (v_flat > 0.0) & (w_flat.sum(dim=-1) > 1e-6)
        idx_a = idx_flat[active_pix]
        w_a = w_flat[active_pix]
        f_a = f_pix[active_pix]
        p_a = p_flat[active_pix]
        v_a = v_flat[active_pix]

        e_pos = torch.zeros((N,), device=device, dtype=torch.float32)
        e_neg = torch.zeros((N,), device=device, dtype=torch.float32)

        if idx_a.shape[0] > 0:
            # Chunk over pixels to bound peak VRAM (< 200 MB)
            chunk = 32768
            kappa = float(self.cfg.kappa)
            for s in range(0, idx_a.shape[0], chunk):
                e = min(idx_a.shape[0], s + chunk)
                ic = idx_a[s:e]              # [C, K]
                wc = w_a[s:e]                # [C, K]
                fc = f_a[s:e]                # [C, D]
                pc = p_a[s:e]                # [C]
                vc = v_a[s:e]                # [C]

                valid_k = (ic >= 0) & (wc > 1e-7)
                ic_safe = ic.clamp_min(0)
                if kappa > 0.0:
                    g_feats = self.feats[ic_safe]                     # [C, K, D]
                    sim = (g_feats * fc[:, None, :]).sum(dim=-1)      # [C, K]
                    # Ray-level posterior responsibility: r_i(u) propto w_i(u) * exp(kappa * <f_i, F_u>)
                    log_r = torch.log(wc.clamp_min(1e-8)) + kappa * sim
                    log_r = log_r.masked_fill(~valid_k, -1e9)
                    r = torch.softmax(log_r, dim=-1) * valid_k.float()
                    # Scale total mass by pixel alpha = sum_k w_k(u) so transparent background rays contribute less
                    alpha_u = wc.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    contrib = r * alpha_u * (conf * vc[:, None])
                else:
                    contrib = wc * valid_k.float() * (conf * vc[:, None])

                e_pos.scatter_add_(0, ic_safe.reshape(-1), (contrib * pc[:, None]).reshape(-1))
                e_neg.scatter_add_(0, ic_safe.reshape(-1), (contrib * (1.0 - pc)[:, None]).reshape(-1))

        # Add direct boosted ray evidence at exact clicked pixel locations
        if self.cfg.click_boost > 0.0:
            for (x, y), lbl in zip(pts, lbls):
                sx = int(max(0, min(W - 1, round(x / max(1, self.downscale)))))
                sy = int(max(0, min(H - 1, round(y / max(1, self.downscale)))))
                ic = indices[sy, sx]
                wc = weights[sy, sx]
                valid_k = (ic >= 0) & (wc > 1e-7)
                if not valid_k.any():
                    continue
                ic_v = ic[valid_k]
                wc_v = wc[valid_k]
                if self.cfg.kappa > 0.0:
                    sim = self.feats[ic_v] @ fmap[sy, sx]
                    r = torch.softmax(torch.log(wc_v.clamp_min(1e-8)) + self.cfg.kappa * sim, dim=0)
                else:
                    r = wc_v / wc_v.sum().clamp_min(1e-8)
                if lbl == 1:
                    e_pos.scatter_add_(0, ic_v, self.cfg.click_boost * r)
                else:
                    e_neg.scatter_add_(0, ic_v, self.cfg.click_boost * r)

        return e_pos, e_neg

    @torch.no_grad()
    def _solve_3d_map(self, e_pos: Tensor, e_neg: Tensor) -> Tensor:
        """Fit natural-prevalence weighted logistic MAP with 3D radial proximity gate on GPU."""
        e_tot = e_pos + e_neg
        active = e_tot > 1e-4
        if int(active.sum().item()) < 8 or float(e_pos.sum().item()) < 1e-4 or float(e_neg.sum().item()) < 1e-4:
            return torch.full((self.gs.num_gaussians,), 0.5, device=self.gs.device, dtype=torch.float32)

        # Sqrt-tempered class prevalence: prevents 99:1 background domination on unseen views
        # while avoiding 50:50 over-segmentation of distant room background in 360-degree scenes.
        pos_sum = e_pos[active].sum().clamp_min(1e-6)
        neg_sum = e_neg[active].sum().clamp_min(1e-6)
        raw_p = float((pos_sum / (pos_sum + neg_sum)).item())
        target_p = min(0.5, max(0.08, math.sqrt(max(raw_p, 1e-4))))
        budget = 2000.0
        w_pos = e_pos[active] * (budget * target_p / pos_sum)
        w_neg = e_neg[active] * (budget * (1.0 - target_p) / neg_sum)
        w_tot = w_pos + w_neg
        y_soft = w_pos / w_tot.clamp_min(1e-12)

        # Build design matrix with 3D radial distance to positive-evidence centroid
        rad_gate = None
        if self.cfg.use_spatial_feats:
            means = self.gs.means.to(device=self.gs.device, dtype=torch.float32)
            pos_w = e_pos / e_pos.sum().clamp_min(1e-8)
            mu_pos = (means * pos_w[:, None]).sum(dim=0, keepdim=True)
            dist = torch.norm(means - mu_pos, dim=-1, keepdim=True)
            sigma_pos = torch.sqrt(((dist ** 2) * pos_w[:, None]).sum()).clamp_min(0.1)
            norm_d = dist / sigma_pos
            rad_feat = norm_d.clamp(0.0, 5.0) * self.cfg.spatial_scale
            X_full = torch.cat([self._X[:, :-1], rad_feat, self._X[:, -1:]], dim=-1)
            # Soft spatial envelope suppresses far-away (>3.5 sigma) identical-looking background
            rad_gate = torch.exp(-0.5 * (norm_d[:, 0] / 3.5).clamp_min(0.0) ** 4)
        else:
            X_full = self._X

        X_a = X_full[active]
        D = X_a.shape[1]
        reg = torch.full((D,), float(self.cfg.lam), device=self.gs.device, dtype=torch.float32)
        reg[-1] = 1e-4  # Minimal regularization on bias

        theta = torch.zeros((D,), device=self.gs.device, dtype=torch.float32)
        for _ in range(self.cfg.newton_steps):
            logits = (X_a @ theta).clamp(-20.0, 20.0)
            p = torch.sigmoid(logits)
            grad = X_a.T @ (w_tot * (p - y_soft)) + reg * theta
            hess_w = (w_tot * p * (1.0 - p)).clamp_min(1e-8)
            H = (X_a * hess_w[:, None]).T @ X_a + torch.diag(reg)
            step = torch.linalg.solve(H, grad)
            theta = theta - step

        self._theta = theta
        s_prior = torch.sigmoid((X_full @ theta).clamp(-20.0, 20.0))
        if rad_gate is not None:
            s_prior = s_prior * rad_gate
        return s_prior

    @torch.no_grad()
    def add_click(self, cam: Camera, pixel_xy: tuple[int, int], positive: bool = True) -> None:
        pts, lbls = self._clicks_by_view.setdefault(cam.name, ([], []))
        pts.append((int(pixel_xy[0]), int(pixel_xy[1])))
        lbls.append(1 if positive else 0)

        self._view_evidence[cam.name] = self._compute_view_ray_evidence(cam, pts, lbls)

        e_pos = sum(v[0] for v in self._view_evidence.values())
        e_neg = sum(v[1] for v in self._view_evidence.values())
        assert isinstance(e_pos, Tensor) and isinstance(e_neg, Tensor)

        if self.cfg.use_semantic_prior:
            s_prior = self._solve_3d_map(e_pos, e_neg)
            a_p = float(self.cfg.prior_strength)
            self._scores = (a_p * s_prior + e_pos) / (a_p + e_pos + e_neg).clamp_min(1e-8)
        else:
            self._scores = e_pos / (e_pos + e_neg).clamp_min(1e-8)

    @torch.no_grad()
    def scores(self) -> Tensor:
        return self._scores

    @torch.no_grad()
    def selection(self, threshold: float = 0.5) -> Tensor:
        return self._scores > threshold

    @torch.no_grad()
    def render_mask(self, cam: Camera, downscale: int | None = None, threshold: float = 0.5) -> Tensor:
        ds = self.downscale if downscale is None else int(downscale)
        out = rasterize(self.gs, cam, colors=self._scores[:, None], downscale=ds)
        return (out.image[..., 0] / out.alpha[..., 0].clamp_min(1e-6)) > threshold
