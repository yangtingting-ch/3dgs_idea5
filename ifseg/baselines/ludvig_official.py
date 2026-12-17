"""Official LUDVIG GraphDiffusionSeg adapter calling third_party/ludvig graph utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch import Tensor

from ifseg.data.base import Camera, Scene
from ifseg.gs.accumulate import accumulate, scaled_hw
from ifseg.gs.model import GaussianModel
from ifseg.gs.render import rasterize
from ifseg.teacher.sam2_features import get_sam2_predictor


def _import_ludvig_graph():
    repo = Path(__file__).resolve().parents[2] / "third_party" / "ludvig"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from utils.graph import energy_fn, query_neighbors
    return energy_fn, query_neighbors


class LUDVIGOfficialBaseline:
    """Official LUDVIG GraphDiffusionSeg: LogisticRegression + kNN graph diffusion."""

    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        feats: Tensor,
        setup_sec: float = 0.0,
        downscale: int = 2,
        num_neighbors: int = 64,
        num_iterations: int = 50,
        feature_bandwidth: float = 5.0,
        reg_bandwidth: float = 1.0,
        logreg_c: float = 0.01,
        patch_radius: int = 8,
    ) -> None:
        self.gs = gs
        self.scene = scene
        self.feats = F.normalize(feats.to(device=gs.device, dtype=torch.float32), dim=-1)
        self._setup_sec = float(setup_sec)
        self.downscale = int(downscale)
        self.num_neighbors = int(num_neighbors)
        self.num_iterations = int(num_iterations)
        self.feature_bandwidth = float(feature_bandwidth)
        self.reg_bandwidth = float(reg_bandwidth)
        self.logreg_c = float(logreg_c)
        self.patch_radius = int(patch_radius)

        self._energy_fn, self._query_neighbors = _import_ludvig_graph()
        self._knn_idx: np.ndarray | None = None
        self._feat_dists: Tensor | None = None
        self._clicks: list[tuple[Camera, tuple[int, int], bool]] = []
        self._scores = torch.zeros((gs.num_gaussians,), device=gs.device, dtype=torch.float32)

    def setup_seconds(self) -> float:
        return self._setup_sec

    def _ensure_knn(self) -> None:
        if self._knn_idx is not None:
            return
        # Official LUDVIG query_neighbors via scipy cKDTree on 3D Gaussian centers
        knn_idx, _ = self._query_neighbors(self.gs.means.detach(), num_neighbors=self.num_neighbors)
        self._knn_idx = knn_idx
        # Chunked pairwise L2 feature distances (mathematically identical to GraphDiffusion.precompute_similarities)
        N, K = knn_idx.shape
        dists = torch.empty((N, K), device=self.gs.device, dtype=torch.float32)
        chunk = 16384
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            nb = torch.from_numpy(knn_idx[s:e]).to(self.gs.device, dtype=torch.long)
            diff = self.feats[s:e, None, :] - self.feats[nb]
            dists[s:e] = torch.norm(diff, dim=-1)
        self._feat_dists = dists

    def reset(self, scene: Scene | None = None) -> None:
        if scene is not None:
            self.scene = scene
        self._clicks.clear()
        self._scores.zero_()

    def add_click(self, cam: Camera, pixel_xy: tuple[int, int], positive: bool = True) -> None:
        self._ensure_knn()
        self._clicks.append((cam, (int(pixel_xy[0]), int(pixel_xy[1])), bool(positive)))
        self._recompute()

    def _recompute(self) -> None:
        assert self._knn_idx is not None and self._feat_dists is not None
        device = self.gs.device
        N, K = self._knn_idx.shape

        # 1. Generate 2D mask per clicked view via SAM2 (matching official LUDVIG dif_SPIn/dif_NVOS),
        # then inverse-render (+1 fg / -1 bg) to get initial_features and weights Z.
        by_cam: dict[str, tuple[Camera, list[tuple[int, int]], list[int]]] = {}
        for cam, (x, y), pos in self._clicks:
            entry = by_cam.setdefault(cam.name, (cam, [], []))
            entry[1].append((x, y))
            entry[2].append(1 if pos else 0)

        cams_list = [v[0] for v in by_cam.values()]
        sam = get_sam2_predictor()
        masks_by_cam: dict[str, Tensor] = {}
        for cname, (c, pts, lbls) in by_cam.items():
            hw = scaled_hw(c, self.downscale)
            if not any(l == 1 for l in lbls):
                m = torch.zeros(hw, device=device, dtype=torch.float32)
                masks_by_cam[cname] = -torch.ones_like(m)
                continue
            img = np.asarray(Image.open(c.image_path).convert("RGB"))
            with torch.inference_mode():
                sam.set_image(img)
                ms, scs, _ = sam.predict(
                    point_coords=np.asarray(pts, dtype=np.float32),
                    point_labels=np.asarray(lbls, dtype=np.int32),
                    multimask_output=True,
                )
            best = int(np.argmax(scs))
            m_cpu = torch.from_numpy(ms[best].astype(np.float32))
            m = m_cpu.to(device=device)
            if m.shape != hw:
                m = F.interpolate(m[None, None], size=hw, mode="nearest")[0, 0]
            masks_by_cam[cname] = torch.where(m > 0.5, 1.0, -1.0)

        def _click_map(c: Camera) -> Tensor:
            signed = masks_by_cam[c.name]
            return torch.stack([signed, torch.ones_like(signed)], dim=-1)

        acc = accumulate(self.gs, cams_list, _click_map, D=2, downscale=self.downscale, chunk_D=2)
        init_f = acc[:, 0]
        Z = acc[:, 1]
        pos_mask = init_f > 0.1 * Z.clamp_min(1e-6)
        neg_mask = init_f < -0.1 * Z.clamp_min(1e-6)

        if not pos_mask.any():
            self._scores.zero_()
            return

        # 2. Official GraphDiffusionSeg.compute_regularizer (LogisticRegression or RBF fallback)
        if neg_mask.any():
            pmask = pos_mask | neg_mask
            fn_all = self.feats.cpu().numpy()
            fn_tr = self.feats[pmask].cpu().numpy()
            y_tr = pos_mask[pmask].cpu().numpy().astype(int)
            w_tr = Z[pmask].clamp_min(1e-6).cpu().numpy()
            clf = LogisticRegression(C=self.logreg_c, class_weight="balanced", max_iter=200)
            clf.fit(fn_tr, y_tr, sample_weight=w_tr)
            reg_sim = torch.from_numpy(clf.predict_proba(fn_all)[:, 1]).to(device=device, dtype=torch.float32)
            reg_sim = reg_sim.clamp(1e-6, 1.0) ** (1.0 / self.reg_bandwidth)
        else:
            reg_proto = self.feats[pos_mask].mean(dim=0, keepdim=True)
            d_reg = torch.norm(self.feats - reg_proto, dim=-1)
            reg_sim = self._energy_fn(d_reg, self.reg_bandwidth, pos_mask)

        # 3. Official GraphDiffusionSeg similarity + binarize=1e-5 + sparse diffusion
        sim = self._energy_fn(self._feat_dists, self.feature_bandwidth, pos_mask)
        nb_t = torch.from_numpy(self._knn_idx).to(device=device, dtype=torch.long)
        sim = sim * torch.sqrt(reg_sim[nb_t] * reg_sim[:, None])
        sim = (sim > 1e-5).to(dtype=torch.float32)

        d_left = sim.sum(dim=1, keepdim=True).clamp_min(1.0)
        sim = sim / d_left

        f_cur = (pos_mask.float() * Z).clamp_min(0.0)
        f_cur = f_cur / f_cur.sum().clamp_min(1e-8)
        for _ in range(self.num_iterations):
            f_next = (sim * f_cur[nb_t]).sum(dim=1)
            s_sum = f_next.sum()
            if float(s_sum) < 1e-12:
                break
            f_cur = f_next / s_sum

        # Combine diffused support (f_cur > 0) with reg_sim as in official GraphDiffusionSeg.__call__
        out = ((f_cur > 0.0).float() * reg_sim).clamp(0.0, 1.0)
        if float((out > 0.5).float().mean().item()) < 1e-5:
            out = reg_sim
        self._scores = out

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
