"""F2 training & ScanNet val evaluation for GaussianInteractiveDecoder."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ifseg.feedforward.decoder import DecoderCfg, GaussianInteractiveDecoder, build_super_tokens


def _focal_dice_opacity_loss(logits: Tensor, target: Tensor, opacity: Tensor) -> Tensor:
    """Focal + Dice + Opacity-weighted BCE loss."""
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = probs * target + (1.0 - probs) * (1.0 - target)
    focal = (((1.0 - pt) ** 2.0) * bce).mean()

    # Soft Dice
    inter = (probs * target).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + target.sum() + 1.0)

    # Opacity-weighted BCE (emphasizes opaque foreground & penalizes floater FPs)
    w_op = 0.5 + opacity.clamp(0.0, 1.0)
    op_bce = (bce * w_op).mean()
    return focal + dice + 0.5 * op_bce


def _simulate_partial_noisy_2d_evidence(
    coord: Tensor,
    gt: Tensor,
    opacity: Tensor,
    rng: np.random.Generator,
) -> Tensor:
    """Simulate a clicked-view 2D SAM2 mask back-projected onto 3D voxels ``[M, 3]``.

    Mimics real 2D-to-3D projection:
      1. Partial visibility: only the front-facing hemisphere from a random virtual camera
         is observed (``conf_obs = 1``); back-side voxels stay unobserved (``conf_obs = 0``),
         forcing the decoder to learn 3D back-side completion.
      2. Boundary & floater leakage: nearby background voxels and low-opacity floaters
         receive noisy positive probability, teaching the quality gate to suppress floaters.
    """
    M = coord.shape[0]
    device = coord.device
    pos_idx = torch.where(gt > 0.5)[0]
    if pos_idx.numel() == 0:
        return torch.zeros((M, 3), device=device, dtype=torch.float32)

    center = coord[pos_idx].mean(dim=0, keepdim=True)
    # Random virtual view direction
    vdir = torch.from_numpy(rng.normal(size=(1, 3)).astype(np.float32)).to(device)
    vdir = F.normalize(vdir, dim=-1)
    proj = ((coord - center) * vdir).sum(dim=-1)
    # Front-facing half-space (with slight random offset) is observed
    thresh = float(rng.uniform(-0.15, 0.15))
    obs = (proj > thresh).float()

    # Base soft foreground probability on observed voxels
    p_fg = gt.clone()
    # Add boundary dilation/erosion noise around object centroid radius
    dist = torch.norm(coord - center, dim=-1)
    rad = torch.quantile(dist[pos_idx], 0.90).clamp_min(0.1)
    near_bg = (gt < 0.5) & (dist < rad * 1.35) & (obs > 0.5)
    # Low-opacity floaters near object leak positive probability (mimics 2D mask ray bleeding)
    floater_leak = near_bg & (opacity < 0.35)
    p_fg = torch.where(floater_leak, torch.full_like(p_fg, float(rng.uniform(0.55, 0.85))), p_fg)

    # Random edge dropout on observed foreground (plus occasional heavy under-segmentation so
    # the decoder learns not to collapse when a real SAM2 2D mask misses part of the object).
    if rng.random() < 0.20:
        drop_p = float(rng.uniform(0.40, 0.80))
    else:
        drop_p = float(rng.uniform(0.05, 0.20))
    drop_mask = (torch.rand((M,), device=device) < drop_p) & (gt > 0.5)
    p_fg = torch.where(drop_mask, torch.full_like(p_fg, 0.15), p_fg)

    # Smooth toward [0.05, 0.95] and zero out unobserved voxels
    p_fg = (p_fg * 0.9 + 0.05) * obs
    p_bg = (1.0 - p_fg) * obs
    return torch.stack([p_fg, p_bg, obs], dim=-1)


def _sample_next_3d_click(
    coord: Tensor,
    gt: Tensor,
    pred_bin: Tensor | None,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Sample next 3D voxel index and label (1=pos, 0=neg) from largest FN/FP set."""
    if pred_bin is None:
        pos_idx = torch.where(gt > 0.5)[0]
        # Pick near interior centroid with slight jitter
        center = coord[pos_idx].mean(dim=0, keepdim=True)
        d = torch.norm(coord[pos_idx] - center, dim=-1)
        topk = min(max(1, pos_idx.numel() // 4), 256)
        cand = pos_idx[torch.topk(d, topk, largest=False).indices]
        pick = int(cand[int(rng.integers(0, cand.numel()))].item())
        return pick, 1

    fn = (gt > 0.5) & (~pred_bin)
    fp = (gt < 0.5) & pred_bin
    n_fn = int(fn.sum().item())
    n_fp = int(fp.sum().item())
    if n_fn == 0 and n_fp == 0:
        pos_idx = torch.where(gt > 0.5)[0]
        return int(pos_idx[int(rng.integers(0, pos_idx.numel()))].item()), 1
    if n_fn >= n_fp:
        idx = torch.where(fn)[0]
        return int(idx[int(rng.integers(0, idx.numel()))].item()), 1
    idx = torch.where(fp)[0]
    return int(idx[int(rng.integers(0, idx.numel()))].item()), 0


def _compute_iou_bin(pred: Tensor, gt_bool: Tensor) -> float:
    inter = float((pred & gt_bool).sum().item())
    union = float((pred | gt_bool).sum().item())
    return inter / union if union > 0.0 else 1.0


@torch.no_grad()
def evaluate_val(
    model: GaussianInteractiveDecoder,
    val_scenes: list[dict],
    mode: str = "pure3d",
    max_clicks: int = 10,
    seed: int = 0,
) -> dict:
    """Evaluate decoder on all ScanNet val instances in ``pure3d`` or ``guided2d`` mode."""
    model.eval()
    rng = np.random.default_rng(seed)
    noc85_list, noc90_list, iou1_list, iou3_list, iou5_list, lats_ms = [], [], [], [], [], []

    for sc in val_scenes:
        coord = sc["voxel_coord"].cuda()
        feat = sc["voxel_feat"].cuda().float()
        qual = sc["voxel_quality"].cuda()
        inst = sc["voxel_instance"].cuda()
        super_cache = build_super_tokens(coord, model.cfg.super_grid_size, model.cfg.max_super_tokens)

        for iid in sc["valid_instances"]:
            gt = (inst == iid).float()
            gt_bool = gt > 0.5
            if int(gt_bool.sum().item()) < 50:
                continue

            ev2d = _simulate_partial_noisy_2d_evidence(coord, gt, qual[:, 0], rng) if mode == "guided2d" else None
            has_2d = 1.0 if mode == "guided2d" else 0.0

            click_ids: list[int] = []
            click_lbls: list[int] = []
            prev_mask: Tensor | None = None
            pred_bin: Tensor | None = None
            ious: list[float] = []

            for k in range(1, max_clicks + 1):
                cid, clbl = _sample_next_3d_click(coord, gt, pred_bin, rng)
                click_ids.append(cid)
                click_lbls.append(clbl)

                c_idx = torch.tensor(click_ids, device=coord.device, dtype=torch.long)
                c_lbl = torch.tensor(click_lbls, device=coord.device, dtype=torch.float32)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits = model(
                    coord, feat, qual,
                    coord[c_idx], feat[c_idx], c_lbl,
                    prev_mask=prev_mask, evidence_2d=ev2d, has_2d=has_2d,
                    super_cache=super_cache,
                )
                probs = torch.sigmoid(logits)
                torch.cuda.synchronize()
                lats_ms.append((time.perf_counter() - t0) * 1000.0)

                prev_mask = probs
                pred_bin = probs > 0.5
                iou = _compute_iou_bin(pred_bin, gt_bool)
                ious.append(iou)
                if iou >= 0.90:
                    break

            n85 = next((i + 1 for i, v in enumerate(ious) if v >= 0.85), max_clicks)
            n90 = next((i + 1 for i, v in enumerate(ious) if v >= 0.90), max_clicks)
            noc85_list.append(n85)
            noc90_list.append(n90)
            iou1_list.append(ious[0] * 100.0)
            iou3_list.append(ious[min(2, len(ious) - 1)] * 100.0)
            iou5_list.append(ious[min(4, len(ious) - 1)] * 100.0)

    return {
        "mode": mode,
        "n_instances": len(noc85_list),
        "NoC@85": round(float(np.mean(noc85_list)), 2),
        "NoC@90": round(float(np.mean(noc90_list)), 2),
        "mIoU@1": round(float(np.mean(iou1_list)), 2),
        "mIoU@3": round(float(np.mean(iou3_list)), 2),
        "mIoU@5": round(float(np.mean(iou5_list)), 2),
        "lat_p50_ms": round(float(np.percentile(lats_ms, 50)), 2) if lats_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--insts-per-scene", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--modality-drop", type=float, default=0.4)
    parser.add_argument("--no-quality-gate", action="store_true")
    parser.add_argument("--out", default="experiments/20261222_f2_decoder")
    args = parser.parse_args()

    cache_root = Path(
        args.cache_root or Path(os.environ.get("IFSEG_CACHE", "/data/ytt/idea5_cache")) / "scenesplat_feats"
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_paths = sorted((cache_root / "train").glob("*.pt"))
    val_paths = sorted((cache_root / "val").glob("*.pt"))
    print(f"Found {len(train_paths)} train scenes, {len(val_paths)} val scenes")

    # Pre-load val scenes (only 5 scenes) into CPU RAM for fast periodic evaluation
    val_scenes = [torch.load(p, map_location="cpu", weights_only=False) for p in val_paths]

    cfg = DecoderCfg(use_quality_gate=(not args.no_quality_gate))
    model = GaussianInteractiveDecoder(cfg).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GaussianInteractiveDecoder params: {n_params:,} (use_quality_gate={cfg.use_quality_gate})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    rng = np.random.default_rng(0)
    best_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        ep_losses = []
        order = list(train_paths)
        random.Random(epoch).shuffle(order)

        for p in order:
            sc = torch.load(p, map_location="cpu", weights_only=False)
            inst_ids = [i for i in sc["valid_instances"] if int((sc["voxel_instance"] == i).sum().item()) >= 50]
            if not inst_ids:
                continue

            coord = sc["voxel_coord"].cuda()
            feat = sc["voxel_feat"].cuda().float()
            qual = sc["voxel_quality"].cuda()
            inst = sc["voxel_instance"].cuda()
            super_cache = build_super_tokens(coord, cfg.super_grid_size, cfg.max_super_tokens)

            sampled = rng.choice(inst_ids, size=min(args.insts_per_scene, len(inst_ids)), replace=False)
            for iid in sampled:
                gt = (inst == int(iid)).float()
                use_2d = bool(rng.random() >= args.modality_drop)
                ev2d = _simulate_partial_noisy_2d_evidence(coord, gt, qual[:, 0], rng) if use_2d else None
                has_2d = 1.0 if use_2d else 0.0

                n_rounds = int(rng.integers(1, 9))  # 1..8 interactive rounds
                click_ids: list[int] = []
                click_lbls: list[int] = []
                prev_mask: Tensor | None = None
                pred_bin: Tensor | None = None

                # Rounds 1..n_rounds-1 without grad (RITM/AGILE3D iterative simulation)
                with torch.no_grad():
                    for _ in range(n_rounds - 1):
                        cid, clbl = _sample_next_3d_click(coord, gt, pred_bin, rng)
                        click_ids.append(cid)
                        click_lbls.append(clbl)
                        c_idx = torch.tensor(click_ids, device=coord.device, dtype=torch.long)
                        c_lbl = torch.tensor(click_lbls, device=coord.device, dtype=torch.float32)
                        logits_ng = model(
                            coord, feat, qual,
                            coord[c_idx], feat[c_idx], c_lbl,
                            prev_mask=prev_mask, evidence_2d=ev2d, has_2d=has_2d,
                            super_cache=super_cache,
                        )
                        prev_mask = torch.sigmoid(logits_ng)
                        pred_bin = prev_mask > 0.5

                # Final round with gradient
                cid, clbl = _sample_next_3d_click(coord, gt, pred_bin, rng)
                click_ids.append(cid)
                click_lbls.append(clbl)
                c_idx = torch.tensor(click_ids, device=coord.device, dtype=torch.long)
                c_lbl = torch.tensor(click_lbls, device=coord.device, dtype=torch.float32)

                logits = model(
                    coord, feat, qual,
                    coord[c_idx], feat[c_idx], c_lbl,
                    prev_mask=prev_mask, evidence_2d=ev2d, has_2d=has_2d,
                    super_cache=super_cache,
                )
                loss = _focal_dice_opacity_loss(logits, gt, qual[:, 0])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_losses.append(float(loss.item()))

        sched.step()
        mean_loss = float(np.mean(ep_losses))
        dt = time.perf_counter() - t_ep

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_3d = evaluate_val(model, val_scenes, mode="pure3d", max_clicks=10, seed=0)
            val_2d3d = evaluate_val(model, val_scenes, mode="guided2d", max_clicks=10, seed=0)
            score = 0.5 * val_3d["mIoU@5"] + 0.5 * val_2d3d["mIoU@5"]
            print(
                f"Epoch {epoch:02d}/{args.epochs} loss={mean_loss:.4f} ({dt:.1f}s) | "
                f"Val Pure3D: NoC85={val_3d['NoC@85']:.2f} mIoU@1/5={val_3d['mIoU@1']:.1f}/{val_3d['mIoU@5']:.1f}% ({val_3d['lat_p50_ms']:.1f}ms) | "
                f"Val 2D+3D: NoC85={val_2d3d['NoC@85']:.2f} mIoU@1/5={val_2d3d['mIoU@1']:.1f}/{val_2d3d['mIoU@5']:.1f}%"
            )
            history.append({"epoch": epoch, "loss": mean_loss, "val_pure3d": val_3d, "val_guided2d": val_2d3d})
            if score > best_score:
                best_score = score
                torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "epoch": epoch}, out_dir / "best.pt")
        else:
            print(f"Epoch {epoch:02d}/{args.epochs} loss={mean_loss:.4f} ({dt:.1f}s)")

    (out_dir / "metrics.json").write_text(json.dumps({"cfg": asdict(cfg), "history": history}, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint and metrics to {out_dir}")


if __name__ == "__main__":
    main()
