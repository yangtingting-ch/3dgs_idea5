"""Feed-forward Gaussian-Native Cross-Attention Interactive Decoder (F2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class DecoderCfg:
    """Configuration for :class:`GaussianInteractiveDecoder`."""

    in_feat_dim: int = 768
    quality_dim: int = 5
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 3
    max_super_tokens: int = 2048
    super_grid_size: float = 0.16
    use_quality_gate: bool = True
    dropout: float = 0.0


def build_super_tokens(
    voxel_coord: Tensor,
    grid_size: float = 0.16,
    max_tokens: int = 2048,
) -> tuple[Tensor, int]:
    """Pool ``M`` fine voxels into ``S <= max_tokens`` coarse super-tokens on GPU.

    Returns ``(super_inv [M] int64, S)`` with zero CPU sync overhead beyond grid adaptation.
    """
    c_min = voxel_coord.min(dim=0, keepdim=True).values
    gs = float(grid_size)
    inv = torch.zeros((voxel_coord.shape[0],), device=voxel_coord.device, dtype=torch.long)
    S = 1
    for _ in range(6):
        gc = torch.floor((voxel_coord - c_min) / gs).to(torch.long)
        # Hash 3D integer coords into 1D int64 key
        span_y = int(gc[:, 1].max().item()) + 2
        span_z = int(gc[:, 2].max().item()) + 2
        keys = (gc[:, 0] * span_y + gc[:, 1]) * span_z + gc[:, 2]
        uniq, inv = torch.unique(keys, return_inverse=True)
        S = int(uniq.shape[0])
        if S <= max_tokens:
            break
        gs *= 1.35
    return inv, S


def compute_relative_click_features(
    voxel_coord: Tensor,
    voxel_feat: Tensor,
    click_coords: Tensor,
    click_feats: Tensor,
    click_labels: Tensor,
) -> Tensor:
    """Compute category-agnostic relative semantic & multi-scale spatial features ``[M, 11]``."""
    M = voxel_coord.shape[0]
    device = voxel_coord.device
    pos_mask = click_labels > 0.5
    neg_mask = ~pos_mask

    # Cosine similarities (voxel_feat and click_feats are L2-normalized)
    if pos_mask.any():
        p_sim = voxel_feat @ click_feats[pos_mask].T  # [M, Tp]
        max_pos_sim = p_sim.max(dim=-1, keepdim=True).values
        mean_pos_sim = p_sim.mean(dim=-1, keepdim=True)
        p_dist = torch.cdist(voxel_coord, click_coords[pos_mask]).min(dim=-1, keepdim=True).values
        p_rbf = torch.cat([torch.exp(-p_dist / s) for s in (0.15, 0.4, 1.0, 2.5)], dim=-1)
    else:
        max_pos_sim = torch.zeros((M, 1), device=device, dtype=torch.float32)
        mean_pos_sim = torch.zeros((M, 1), device=device, dtype=torch.float32)
        p_rbf = torch.zeros((M, 4), device=device, dtype=torch.float32)

    if neg_mask.any():
        n_sim = voxel_feat @ click_feats[neg_mask].T  # [M, Tn]
        max_neg_sim = n_sim.max(dim=-1, keepdim=True).values
        n_dist = torch.cdist(voxel_coord, click_coords[neg_mask]).min(dim=-1, keepdim=True).values
        n_rbf = torch.cat([torch.exp(-n_dist / s) for s in (0.15, 0.4, 1.0, 2.5)], dim=-1)
    else:
        max_neg_sim = torch.zeros((M, 1), device=device, dtype=torch.float32)
        n_rbf = torch.zeros((M, 4), device=device, dtype=torch.float32)

    return torch.cat([max_pos_sim, mean_pos_sim, max_neg_sim, p_rbf, n_rbf], dim=-1)  # [M, 11]


class _BidirectionalBlock(nn.Module):
    """AGILE3D-style bidirectional cross-attention between click queries and 3DGS super-tokens."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.q2s_norm_q = nn.LayerNorm(dim)
        self.q2s_norm_kv = nn.LayerNorm(dim)
        self.q2s_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.q_self_norm = nn.LayerNorm(dim)
        self.q_self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.q_ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

        self.s2q_norm_q = nn.LayerNorm(dim)
        self.s2q_norm_kv = nn.LayerNorm(dim)
        self.s2q_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.s_ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, q: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
        # q: [1, Q, D], s: [1, S, D]
        qn = self.q2s_norm_q(q)
        sn = self.q2s_norm_kv(s)
        q = q + self.q2s_attn(qn, sn, sn, need_weights=False)[0]

        qn2 = self.q_self_norm(q)
        q = q + self.q_self_attn(qn2, qn2, qn2, need_weights=False)[0]
        q = q + self.q_ffn(q)

        sn2 = self.s2q_norm_q(s)
        qn3 = self.s2q_norm_kv(q)
        s = s + self.s2q_attn(sn2, qn3, qn3, need_weights=False)[0]
        s = s + self.s_ffn(s)
        return q, s


class GaussianInteractiveDecoder(nn.Module):
    """Feed-forward 2D-3D interactive segmentation decoder operating on 3DGS SceneSplat voxels."""

    def __init__(self, cfg: DecoderCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else DecoderCfg()
        D = self.cfg.hidden_dim

        # Scene feature projection (768 -> D)
        self.feat_proj = nn.Sequential(
            nn.Linear(self.cfg.in_feat_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Linear(D, D),
        )

        # Prompt conditioning MLP: [prev_mask(1), evidence_2d(3), has_2d(1), rel_click(11)] = 16
        self.prompt_mlp = nn.Sequential(
            nn.Linear(16, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Linear(D, D),
        )

        # Opacity-Covariance Quality Gate: [opacity, log_s(3), aniso] -> [0, 1]^D
        self.quality_gate = nn.Sequential(
            nn.Linear(self.cfg.quality_dim, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, D),
            nn.Sigmoid(),
        )
        self.quality_embed = nn.Sequential(
            nn.Linear(self.cfg.quality_dim, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, D),
        )

        # Click query encoder
        self.click_type_emb = nn.Embedding(2, D)  # 0=neg, 1=pos
        self.click_pos_mlp = nn.Sequential(nn.Linear(3, D // 2), nn.GELU(), nn.Linear(D // 2, D))
        self.mask_tokens = nn.Parameter(torch.randn(2, D) * 0.02)  # [FG_TOKEN, BG_TOKEN]

        # Bidirectional cross-attention layers on super-tokens
        self.blocks = nn.ModuleList(
            [_BidirectionalBlock(D, self.cfg.num_heads, dropout=self.cfg.dropout) for _ in range(self.cfg.num_layers)]
        )

        # Fine voxel refinement head
        self.fine_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(5.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self,
        voxel_coord: Tensor,
        voxel_feat: Tensor,
        voxel_quality: Tensor,
        click_coords: Tensor,
        click_feats: Tensor,
        click_labels: Tensor,
        prev_mask: Tensor | None = None,
        evidence_2d: Tensor | None = None,
        has_2d: float = 0.0,
        super_cache: tuple[Tensor, int] | None = None,
    ) -> Tensor:
        """Predict per-voxel foreground logits ``[M]`` in one feed-forward pass."""
        M = voxel_coord.shape[0]
        device = voxel_coord.device
        vf = F.normalize(voxel_feat.to(torch.float32), dim=-1)
        cf = F.normalize(click_feats.to(torch.float32), dim=-1)
        vc = voxel_coord.to(torch.float32)
        vq = voxel_quality.to(torch.float32)

        if prev_mask is None:
            prev_mask = torch.zeros((M, 1), device=device, dtype=torch.float32)
        else:
            prev_mask = prev_mask.reshape(M, 1).to(device=device, dtype=torch.float32)

        if evidence_2d is None or has_2d <= 0.0:
            ev = torch.zeros((M, 3), device=device, dtype=torch.float32)
            h2d = torch.zeros((M, 1), device=device, dtype=torch.float32)
        else:
            ev = evidence_2d.reshape(M, 3).to(device=device, dtype=torch.float32)
            h2d = torch.full((M, 1), float(has_2d), device=device, dtype=torch.float32)

        rel = compute_relative_click_features(vc, vf, click_coords.to(torch.float32), cf, click_labels)
        prompt_in = torch.cat([prev_mask, ev, h2d, rel], dim=-1)  # [M, 16]

        h_scene = self.feat_proj(vf)  # [M, D]
        h_prompt = self.prompt_mlp(prompt_in)  # [M, D]
        if self.cfg.use_quality_gate:
            gate = self.quality_gate(vq)
            h_fine = h_scene + gate * h_prompt + self.quality_embed(vq)
        else:
            h_fine = h_scene + h_prompt

        # Opacity-weighted pooling into S <= 2048 super-tokens
        if super_cache is None:
            super_inv, S = build_super_tokens(
                vc, grid_size=self.cfg.super_grid_size, max_tokens=self.cfg.max_super_tokens
            )
        else:
            super_inv, S = super_cache

        op_w = vq[:, 0:1].clamp_min(0.05)  # [M, 1]
        D = h_fine.shape[1]
        s_num = torch.zeros((S, D), device=device, dtype=torch.float32)
        s_den = torch.zeros((S, 1), device=device, dtype=torch.float32)
        s_num.index_add_(0, super_inv, h_fine * op_w)
        s_den.index_add_(0, super_inv, op_w)
        s_tok = (s_num / s_den.clamp_min(1e-6)).unsqueeze(0)  # [1, S, D]

        # Build click query tokens: [FG_MASK, BG_MASK, click_1, ..., click_T]
        c_center = vc.mean(dim=0, keepdim=True)
        c_std = vc.std(dim=0, keepdim=True).clamp_min(0.5)
        c_rel = ((click_coords.to(torch.float32) - c_center) / c_std).clamp(-4.0, 4.0)
        q_clicks = (
            self.feat_proj(cf)
            + self.click_pos_mlp(c_rel)
            + self.click_type_emb(click_labels.long().clamp(0, 1))
        )
        q = torch.cat([self.mask_tokens, q_clicks], dim=0).unsqueeze(0)  # [1, 2+T, D]

        for blk in self.blocks:
            q, s_tok = blk(q, s_tok)

        q_fg = F.normalize(q[0, 0], dim=-1)
        q_bg = F.normalize(q[0, 1], dim=-1)
        h_out = self.fine_head(h_fine + s_tok[0][super_inv])
        h_out = F.normalize(h_out, dim=-1)

        scale = self.logit_scale.exp().clamp(1.0, 30.0)
        logits = scale * (h_out @ (q_fg - q_bg)) + self.logit_bias
        return logits
