"""3D Gaussian Splatting model representation and .ply / .pt checkpoint I/O."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from torch import Tensor


@dataclass
class GaussianModel:
    """Container of activated 3DGS parameters ready for ``gsplat.rasterization``.

    All tensors live on the same device:
      - ``means``: ``[N, 3]`` float32
      - ``quats``: ``[N, 4]`` float32 (unit quaternions, wxyz)
      - ``scales``: ``[N, 3]`` float32 (positive standard deviations)
      - ``opacities``: ``[N]`` float32 (in ``[0, 1]``)
      - ``sh``: ``[N, K, 3]`` float32 (spherical harmonics coefficients)
    """

    means: Tensor
    quats: Tensor
    scales: Tensor
    opacities: Tensor
    sh: Tensor

    @property
    def num_gaussians(self) -> int:
        """Return total number of Gaussians ``N``."""
        return int(self.means.shape[0])

    @property
    def sh_degree(self) -> int:
        """Return active SH degree inferred from ``sh.shape[1] == (deg + 1)**2``."""
        k = int(self.sh.shape[1])
        deg = int(round(math.sqrt(k))) - 1
        if (deg + 1) ** 2 != k:
            raise ValueError(f"Invalid SH basis count {k}; expected (deg + 1)^2.")
        return deg

    @property
    def device(self) -> torch.device:
        """Return device of ``means``."""
        return self.means.device

    def to(self, device: torch.device | str) -> "GaussianModel":
        """Move all Gaussian tensors to ``device``."""
        return GaussianModel(
            means=self.means.to(device),
            quats=self.quats.to(device),
            scales=self.scales.to(device),
            opacities=self.opacities.to(device),
            sh=self.sh.to(device),
        )

    def subset(self, mask: Tensor) -> "GaussianModel":
        """Return a new :class:`GaussianModel` keeping Gaussians where ``mask`` is True."""
        mask = mask.to(dtype=torch.bool, device=self.means.device)
        return GaussianModel(
            means=self.means[mask],
            quats=self.quats[mask],
            scales=self.scales[mask],
            opacities=self.opacities[mask],
            sh=self.sh[mask],
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "GaussianModel":
        """Load a 3DGS model from a ``.ply`` or gsplat ``.pt`` checkpoint."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"3DGS model file not found: {p}")
        if p.suffix.lower() == ".ply":
            return cls.from_ply(p, device=device)
        if p.suffix.lower() in (".pt", ".pth"):
            return cls.from_ckpt(p, device=device)
        raise ValueError(f"Unsupported 3DGS model extension: {p.suffix}")

    @classmethod
    def from_ckpt(cls, path: str | Path, device: torch.device | str = "cpu") -> "GaussianModel":
        """Load a gsplat trainer ``.pt`` checkpoint containing unactivated ``splats``."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        splats = ckpt["splats"] if "splats" in ckpt else ckpt
        means = splats["means"].float()
        quats = splats["quats"].float()
        quats = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scales = torch.exp(splats["scales"].float())
        opacities = torch.sigmoid(splats["opacities"].float()).reshape(-1)
        if "sh0" in splats:
            sh0 = splats["sh0"].float()
            shN = splats.get("shN")
            sh = torch.cat([sh0, shN.float()], dim=1) if shN is not None else sh0
        elif "sh" in splats:
            sh = splats["sh"].float()
        else:
            raise KeyError("Checkpoint splats must contain 'sh0' or 'sh'.")
        return cls(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh).to(device)

    @classmethod
    def from_ply(cls, path: str | Path, device: torch.device | str = "cpu") -> "GaussianModel":
        """Load a standard 3DGS ``.ply`` point cloud."""
        plydata = PlyData.read(str(path))
        vertex = plydata["vertex"]
        prop_names = [p.name for p in vertex.properties]

        means = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=-1).astype(np.float32)
        opacities = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float32)))

        scale_names = sorted((n for n in prop_names if n.startswith("scale_")), key=lambda x: int(x.split("_")[1]))
        scales = np.exp(np.stack([vertex[n] for n in scale_names], axis=-1).astype(np.float32))

        rot_names = sorted((n for n in prop_names if n.startswith("rot_")), key=lambda x: int(x.split("_")[1]))
        quats = np.stack([vertex[n] for n in rot_names], axis=-1).astype(np.float32)
        quats /= np.linalg.norm(quats, axis=-1, keepdims=True).clip(min=1e-8)

        dc = np.stack([vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]], axis=-1).astype(np.float32)[:, None, :]
        rest_names = sorted((n for n in prop_names if n.startswith("f_rest_")), key=lambda x: int(x.split("_")[2]))
        if rest_names:
            rest = np.stack([vertex[n] for n in rest_names], axis=-1).astype(np.float32)
            k_rest = len(rest_names) // 3
            rest = rest.reshape(means.shape[0], 3, k_rest).transpose(0, 2, 1)
            sh = np.concatenate([dc, rest], axis=1)
        else:
            sh = dc

        return cls(
            means=torch.from_numpy(means),
            quats=torch.from_numpy(quats),
            scales=torch.from_numpy(scales),
            opacities=torch.from_numpy(opacities),
            sh=torch.from_numpy(sh),
        ).to(device)

    def save_ply(self, path: str | Path) -> None:
        """Save the Gaussians to a standard 3DGS ``.ply`` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        xyz = self.means.detach().cpu().numpy().astype(np.float32)
        normals = np.zeros_like(xyz)
        sh_np = self.sh.detach().cpu().numpy().astype(np.float32)
        f_dc = sh_np[:, 0, :]
        if sh_np.shape[1] > 1:
            f_rest = sh_np[:, 1:, :].transpose(0, 2, 1).reshape(xyz.shape[0], -1)
        else:
            f_rest = np.zeros((xyz.shape[0], 0), dtype=np.float32)
        opac = torch.logit(self.opacities.detach().cpu().clamp(1e-6, 1.0 - 1e-6)).numpy().astype(np.float32)[:, None]
        scales = torch.log(self.scales.detach().cpu().clamp_min(1e-8)).numpy().astype(np.float32)
        quats = self.quats.detach().cpu().numpy().astype(np.float32)

        attrs = ["x", "y", "z", "nx", "ny", "nz"]
        attrs += [f"f_dc_{i}" for i in range(3)]
        attrs += [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        attrs += ["opacity"]
        attrs += [f"scale_{i}" for i in range(3)]
        attrs += [f"rot_{i}" for i in range(4)]

        dtype = [(a, "f4") for a in attrs]
        arr = np.empty(xyz.shape[0], dtype=dtype)
        merged = np.concatenate([xyz, normals, f_dc, f_rest, opac, scales, quats], axis=1)
        arr[:] = list(map(tuple, merged))
        PlyData([PlyElement.describe(arr, "vertex")]).write(str(out_path))
