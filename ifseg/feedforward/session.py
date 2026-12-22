"""Feed-forward interactive 3DGS segmentation session (Pure-3D & 2D-3D Guided)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from ifseg.cuda.topk import topk_weights
from ifseg.data.base import Camera, Scene
from ifseg.feedforward.decoder import DecoderCfg, GaussianInteractiveDecoder, build_super_tokens
from ifseg.gs.accumulate import scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.teacher.sam2_features import get_sam2_predictor


@dataclass
class FeedForwardSessionCfg:
    """Configuration for :class:`FeedForward3DGSSession`."""

    mode: str = "guided2d"        # "pure3d" or "guided2d"
    topk: int = 16                # Top-K Gaussians per ray for 3D click hit & 2D mask projection
    mask_temp: float = 2.0        # SAM2 soft mask temperature
    obs_half_mass: float = 0.25    # Per-view soft observation saturation: w_v = v_tot / (v_tot + half_mass)
    neg_patch_radius: int = 12    # Local negative patch radius when a view has only negative clicks
    click_boost: float = 1.0      # Direct ray weight boost at clicked pixel


class FeedForward3DGSSession:
    """Interactive 3DGS segmentation via pretrained SceneSplat voxels + feed-forward decoder."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        decoder: GaussianInteractiveDecoder,
        vox_cache: dict,
        cfg: FeedForwardSessionCfg | None = None,
        downscale: int = 2,
        setup_sec: float = 0.0,
        mask_predictor: Callable[[Camera, list[tuple[int, int]], list[int]], tuple[Tensor, float]] | None = None,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.decoder = decoder.eval()
        self.cfg = cfg if cfg is not None else FeedForwardSessionCfg()
        self.downscale = int(downscale)
        self._setup_sec = float(setup_sec)
        self._mask_predictor = mask_predictor

        device = gs.device
        self._vox_coord = vox_cache["voxel_coord"].to(device=device, dtype=torch.float32)
        self._vox_feat = F.normalize(vox_cache["voxel_feat"].to(device=device, dtype=torch.float32), dim=-1)
        self._vox_qual = vox_cache["voxel_quality"].to(device=device, dtype=torch.float32).clone()
        self._inverse = vox_cache["inverse"].to(device=device, dtype=torch.long)
        self._M = int(self._vox_coord.shape[0])
        # Use per-voxel maximum Gaussian opacity so a solid surface voxel is never mislabeled as
        # a low-opacity floater just because an arbitrary transparent Gaussian appeared first in the voxel.
        max_op = torch.zeros((self._M,), device=device, dtype=torch.float32)
        max_op.scatter_reduce_(0, self._inverse, gs.opacities.to(device=device, dtype=torch.float32).clamp(0.0, 1.0), reduce="amax", include_self=False)
        self._vox_qual[:, 0] = max_op

        # Precompute coarse super-tokens once per scene
        self._super_cache = build_super_tokens(
            self._vox_coord,
            grid_size=self.decoder.cfg.super_grid_size,
            max_tokens=self.decoder.cfg.max_super_tokens,
        )

        self._sam_embed_cam: str | None = None
        self._view_topk_cache: dict[str, tuple[Tensor, Tensor]] = {}
        self._clicks_by_view: dict[str, tuple[list[tuple[int, int]], list[int]]] = {}
        self._view_evidence: dict[str, tuple[Tensor, Tensor]] = {}
        self._click_coords: list[Tensor] = []
        self._click_feats: list[Tensor] = []
        self._click_labels: list[int] = []
        self._vox_probs = torch.zeros((self._M,), device=device, dtype=torch.float32)
        self._scores = torch.zeros((gs.num_gaussians,), device=device, dtype=torch.float32)

    @classmethod
    def load_decoder(cls, ckpt_path: str | Path, device: str | torch.device = "cuda") -> GaussianInteractiveDecoder:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        dcfg = DecoderCfg(**ck["cfg"]) if "cfg" in ck else DecoderCfg()
        dec = GaussianInteractiveDecoder(dcfg).to(device)
        sd = ck.get("state_dict", ck.get("model", ck))
        dec.load_state_dict(sd, strict=True)
        dec.eval()
        return dec

    def setup_seconds(self) -> float:
        return self._setup_sec

    def reset(self, scene: Scene | None = None) -> None:
        if scene is not None:
            self.scene = scene
        self._clicks_by_view.clear()
        self._view_evidence.clear()
        self._click_coords.clear()
        self._click_feats.clear()
        self._click_labels.clear()
        self._vox_probs.zero_()
        self._scores.zero_()

    def _get_view_topk(self, cam: Camera) -> tuple[Tensor, Tensor]:
        if cam.name in self._view_topk_cache:
            return self._view_topk_cache[cam.name]
        tk = topk_weights(self.gs, cam, K=self.cfg.topk, downscale=self.downscale)
        ids = tk.ids.to(dtype=torch.long)
        ws = tk.ws.to(dtype=torch.float32)
        self._view_topk_cache[cam.name] = (ids, ws)
        return ids, ws

    def _locate_3d_click_voxel(self, cam: Camera, pixel_xy: tuple[int, int]) -> int:
        """Cast ray at clicked pixel and return the dominant hit voxel index."""
        x, y = int(pixel_xy[0]), int(pixel_xy[1])
        hw = scaled_hw(cam, self.downscale)
        sx = int(max(0, min(hw[1] - 1, round(x / max(1, self.downscale)))))
        sy = int(max(0, min(hw[0] - 1, round(y / max(1, self.downscale)))))

        ids, ws = self._get_view_topk(cam)
        ic = ids[sy, sx]
        wc = ws[sy, sx]

        valid = (ic >= 0) & (wc > 1e-7)
        if valid.any():
            best_k = int(torch.argmax(wc.masked_fill(~valid, -1.0)).item())
            g_idx = int(ic[best_k].item())
            return int(self._inverse[g_idx].item())
        return 0

    def _predict_soft_mask(
        self, cam: Camera, pts: list[tuple[int, int]], lbls: list[int]
    ) -> tuple[Tensor, Tensor, float]:
        """Predict 2D soft mask on ``cam`` without unstable 3D->2D mask_input feedback loops."""
        hw = scaled_hw(cam, self.downscale)
        device = self.gs.device
        if self._mask_predictor is not None:
            prob, conf = self._mask_predictor(cam, pts, lbls)
            prob = prob.to(device=device, dtype=torch.float32)
            return prob, torch.ones_like(prob), float(conf)

        # Negative-only view: only apply localized background suppression around negative clicks
        if not any(l == 1 for l in lbls):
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
                point_coords=np.asarray(pts, dtype=np.float32),
                point_labels=np.asarray(lbls, dtype=np.int32),
                multimask_output=True,
            )

        best = int(np.argmax(scores))
        # On a *different* view when 3D already exists, gently prefer masks consistent with 3D
        other_views = [k for k in self._view_evidence.keys() if k != cam.name]
        if other_views and masks.shape[0] > 1 and float(self._scores.max().item()) > 0.5:
            cur_3d = self.render_mask(cam, downscale=self.downscale).float()
            if float(cur_3d.sum().item()) >= 16.0:
                best_score = -1.0
                for mi in range(masks.shape[0]):
                    m_t = torch.from_numpy(masks[mi].astype(np.float32)).to(device=device)
                    if m_t.shape != hw:
                        m_t = F.interpolate(m_t[None, None], size=hw, mode="nearest")[0, 0]
                    inter = float(((m_t > 0.5) & (cur_3d > 0.5)).sum().item())
                    union = float(((m_t > 0.5) | (cur_3d > 0.5)).sum().item())
                    iou_3d = inter / max(union, 1.0)
                    comb = 0.35 * iou_3d + 0.65 * float(np.clip(scores[mi], 0.0, 1.0))
                    if comb > best_score:
                        best_score = comb
                        best = mi

        conf = float(np.clip(scores[best], 0.1, 1.0))
        # Use SAM2's sharp mask mapped to [0.05, 0.95] (matches F2 training distribution and avoids
        # soft-logit background dilution of foreground voxel probabilities).
        m_bin = torch.from_numpy(masks[best].astype(np.float32)).to(device=device)
        if m_bin.shape != hw:
            m_bin = F.interpolate(m_bin[None, None], size=hw, mode="nearest")[0, 0]
        prob = (m_bin * 0.90 + 0.05).clamp(0.0, 1.0)

        # Collapse guard: if SAM2 collapses to near-empty despite positive clicks, restrict valid
        # support to local click patches so all-zero background rays do not wipe out 3D state.
        if float((m_bin > 0.5).sum().item()) < 16.0:
            valid = torch.zeros(hw, device=device, dtype=torch.float32)
            r = self.cfg.neg_patch_radius
            for (x, y) in pts:
                sx = int(max(0, min(hw[1] - 1, round(x / max(1, self.downscale)))))
                sy = int(max(0, min(hw[0] - 1, round(y / max(1, self.downscale)))))
                valid[max(0, sy - r) : min(hw[0], sy + r + 1), max(0, sx - r) : min(hw[1], sx + r + 1)] = 1.0
            return prob, valid, conf

        # On subsequent corrective views (when an anchor view already exists), a single error click
        # on a corner often makes SAM2 segment only a subpart. Restricting valid support to the
        # predicted foreground mask plus local negative-click patches prevents corrective views
        # from erasing already-segmented parts of the object.
        if other_views:
            valid = (m_bin > 0.5).float()
            r = self.cfg.neg_patch_radius
            for (x, y), l in zip(pts, lbls):
                if l == 0:
                    sx = int(max(0, min(hw[1] - 1, round(x / max(1, self.downscale)))))
                    sy = int(max(0, min(hw[0] - 1, round(y / max(1, self.downscale)))))
                    valid[max(0, sy - r) : min(hw[0], sy + r + 1), max(0, sx - r) : min(hw[1], sx + r + 1)] = 1.0
            return prob, valid, conf

        return prob, torch.ones_like(prob), conf

    @torch.no_grad()
    def _project_2d_to_voxels(
        self, cam: Camera, pts: list[tuple[int, int]], lbls: list[int]
    ) -> tuple[Tensor, Tensor]:
        """Project 2D SAM2 soft mask onto SceneSplat voxels ``(v_pos [M], v_neg [M])``."""
        device = self.gs.device
        prob, valid, conf = self._predict_soft_mask(cam, pts, lbls)
        ids, ws = self._get_view_topk(cam)  # [H, W, K]
        H, W, K = ids.shape

        idx_flat = ids.reshape(-1, K)
        w_flat = ws.reshape(-1, K)
        p_flat = prob.reshape(-1)
        v_flat = valid.reshape(-1)

        active = (v_flat > 0.0) & (w_flat.sum(dim=-1) > 1e-6)
        idx_a = idx_flat[active]
        w_a = w_flat[active]
        p_a = p_flat[active]
        v_a = v_flat[active]

        v_pos = torch.zeros((self._M,), device=device, dtype=torch.float32)
        v_neg = torch.zeros((self._M,), device=device, dtype=torch.float32)

        if idx_a.shape[0] > 0:
            chunk = 65536
            for s in range(0, idx_a.shape[0], chunk):
                e = min(idx_a.shape[0], s + chunk)
                ic = idx_a[s:e]
                wc = w_a[s:e]
                pc = p_a[s:e]
                vc = v_a[s:e]
                valid_k = (ic >= 0) & (wc >= 0.05)
                ic_safe = ic.clamp_min(0)
                vox_c = self._inverse[ic_safe]
                contrib = wc * valid_k.float() * (conf * vc[:, None])
                v_pos.scatter_add_(0, vox_c.reshape(-1), (contrib * pc[:, None]).reshape(-1))
                v_neg.scatter_add_(0, vox_c.reshape(-1), (contrib * (1.0 - pc)[:, None]).reshape(-1))

        if self.cfg.click_boost > 0.0:
            for (x, y), lbl in zip(pts, lbls):
                sx = int(max(0, min(W - 1, round(x / max(1, self.downscale)))))
                sy = int(max(0, min(H - 1, round(y / max(1, self.downscale)))))
                ic = ids[sy, sx]
                wc = ws[sy, sx]
                valid_k = (ic >= 0) & (wc > 1e-7)
                if not valid_k.any():
                    continue
                vox_v = self._inverse[ic[valid_k]]
                r = wc[valid_k] / wc[valid_k].sum().clamp_min(1e-8)
                if lbl == 1:
                    v_pos.scatter_add_(0, vox_v, self.cfg.click_boost * r)
                else:
                    v_neg.scatter_add_(0, vox_v, self.cfg.click_boost * r)

        return v_pos, v_neg

    @torch.no_grad()
    def add_click(self, cam: Camera, pixel_xy: tuple[int, int], positive: bool = True) -> None:
        pts, lbls = self._clicks_by_view.setdefault(cam.name, ([], []))
        pts.append((int(pixel_xy[0]), int(pixel_xy[1])))
        lbls.append(1 if positive else 0)

        v_hit = self._locate_3d_click_voxel(cam, pixel_xy)
        self._click_coords.append(self._vox_coord[v_hit])
        self._click_feats.append(self._vox_feat[v_hit])
        self._click_labels.append(1 if positive else 0)

        c_coords = torch.stack(self._click_coords, dim=0)
        c_feats = torch.stack(self._click_feats, dim=0)
        c_labels = torch.tensor(self._click_labels, device=self.gs.device, dtype=torch.float32)

        evidence_2d = None
        has_2d = 0.0
        if self.cfg.mode == "guided2d":
            self._view_evidence[cam.name] = self._project_2d_to_voxels(cam, pts, lbls)
            # Per-view bounded probability averaging (prevents cross-view background ray oversaturation)
            w_sum = torch.zeros((self._M,), device=self.gs.device, dtype=torch.float32)
            wp_sum = torch.zeros((self._M,), device=self.gs.device, dtype=torch.float32)
            obs_max = torch.zeros((self._M,), device=self.gs.device, dtype=torch.float32)
            for vp, vn in self._view_evidence.values():
                vt = vp + vn
                wv = (vt / (vt + self.cfg.obs_half_mass)).clamp(0.0, 1.0)
                pv = vp / vt.clamp_min(1e-6)
                wp_sum = wp_sum + wv * pv
                w_sum = w_sum + wv
                obs_max = torch.maximum(obs_max, wv)
            p_raw = wp_sum / w_sum.clamp_min(1e-6)
            evidence_2d = torch.stack([p_raw * obs_max, (1.0 - p_raw) * obs_max, obs_max], dim=-1)
            has_2d = 1.0

        prev = self._vox_probs if len(self._click_labels) > 1 else None
        logits = self.decoder(
            self._vox_coord,
            self._vox_feat,
            self._vox_qual,
            c_coords,
            c_feats,
            c_labels,
            prev_mask=prev,
            evidence_2d=evidence_2d,
            has_2d=has_2d,
            super_cache=self._super_cache,
        )
        self._vox_probs = torch.sigmoid(logits)
        self._scores = self._vox_probs[self._inverse]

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
