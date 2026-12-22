"""Pretrained SceneSplat PTv3 native 3DGS backbone wrapper."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ifseg.feedforward.dataset import voxelize_3dgs

DEFAULT_SCENESPLAT_REPO = Path("/data/ytt/Interactive3DGS/SceneSplat")
DEFAULT_SCENESPLAT_CKPT = (
    DEFAULT_SCENESPLAT_REPO
    / "checkpoint"
    / "lang-pretrain-concat-scan-ppv2-matt-mcmc-wo-normal-contrastive.pth"
)


class SceneSplatBackbone:
    """Wrapper around pretrained SceneSplat PointTransformerV3 (11-ch input -> 768-D features)."""

    def __init__(
        self,
        ckpt_path: str | Path = DEFAULT_SCENESPLAT_CKPT,
        scenesplat_repo: str | Path = DEFAULT_SCENESPLAT_REPO,
        grid_size: float = 0.02,
        device: str = "cuda",
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.scenesplat_repo = Path(scenesplat_repo)
        self.grid_size = float(grid_size)
        self.device = torch.device(device)

        if str(self.scenesplat_repo) not in sys.path:
            sys.path.insert(0, str(self.scenesplat_repo))

        from pointcept.models.point_transformer_v3.point_transformer_v3m1_base import (
            PointTransformerV3,
        )

        # Exact architecture from configs/inference/lang-pretrain-pt-v3m1-3dgs.py
        self.model = PointTransformerV3(
            in_channels=11,
            order=("z", "z-trans", "hilbert", "hilbert-trans"),
            stride=(2, 2, 2),
            enc_depths=(2, 2, 2, 6),
            enc_channels=(32, 64, 128, 256),
            enc_num_head=(2, 4, 8, 16),
            enc_patch_size=(1024, 1024, 1024, 1024),
            dec_depths=(2, 2, 2),
            dec_channels=(768, 512, 256),
            dec_num_head=(16, 16, 16),
            dec_patch_size=(1024, 1024, 1024),
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=0.0,
            shuffle_orders=False,
            pre_norm=True,
            enable_rpe=False,
            enable_flash=True,
            upcast_attention=False,
            upcast_softmax=False,
            cls_mode=False,
            pdnorm_bn=False,
            pdnorm_ln=False,
            pdnorm_decouple=True,
            pdnorm_adaptive=False,
            pdnorm_affine=True,
            pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
        )

        ck = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
        raw_sd = ck.get("state_dict", ck)
        backbone_sd = {}
        for k, v in raw_sd.items():
            if k.startswith("module.backbone."):
                backbone_sd[k[len("module.backbone.") :]] = v
            elif k.startswith("backbone."):
                backbone_sd[k[len("backbone.") :]] = v
        missing, unexpected = self.model.load_state_dict(backbone_sd, strict=True)
        assert not missing and not unexpected, f"Mismatch: missing={missing}, unexpected={unexpected}"

        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_scene(self, gs_dict: dict[str, Any], max_voxels: int = 300_000) -> dict[str, Tensor]:
        """Run one feed-forward PTv3 pass over a 3DGS scene.

        Returns CPU tensors:
            - ``voxel_coord``: ``[M, 3]`` float32
            - ``voxel_feat``: ``[M, 768]`` float16 (L2-normalized)
            - ``voxel_quality``: ``[M, 5]`` float32
            - ``voxel_idx``: ``[M]`` int64 (representative Gaussian index per voxel)
            - ``inverse``: ``[N]`` int64 (maps all N Gaussians -> voxel index in ``[0, M)``)
        """
        coord = gs_dict["coord"]
        unique_idx, grid_coord, inverse = voxelize_3dgs(coord, grid_size=self.grid_size, max_voxels=max_voxels)

        c_vox = coord[unique_idx]
        # CenterShift (apply_z=True as in SceneSplat inference config)
        c_centered = c_vox - c_vox.mean(dim=0, keepdim=True)

        # feat_keys = ("color", "opacity", "quat", "scale") -> 11 channels
        feat_11 = torch.cat(
            [
                gs_dict["color"][unique_idx],
                gs_dict["opacity"][unique_idx],
                gs_dict["quat"][unique_idx],
                gs_dict["scale"][unique_idx],
            ],
            dim=-1,
        )

        data_dict = {
            "coord": c_centered.to(self.device, dtype=torch.float32),
            "grid_coord": grid_coord.to(self.device, dtype=torch.int32),
            "feat": feat_11.to(self.device, dtype=torch.float32),
            "offset": torch.tensor([c_vox.shape[0]], device=self.device, dtype=torch.int32),
        }

        with torch.amp.autocast("cuda", dtype=torch.float16):
            point = self.model(data_dict)
            vox_feat = point.feat.to(torch.float32)
            vox_feat = torch.nn.functional.normalize(vox_feat, dim=-1)

        out = {
            "voxel_coord": c_vox.cpu().to(torch.float32),
            "voxel_feat": vox_feat.cpu().to(torch.float16),
            "voxel_quality": gs_dict["quality"][unique_idx].cpu().to(torch.float32),
            "voxel_idx": unique_idx.cpu(),
            "inverse": inverse.cpu(),
        }
        if gs_dict.get("instance") is not None:
            out["voxel_instance"] = gs_dict["instance"][unique_idx].cpu().to(torch.int32)
        return out
