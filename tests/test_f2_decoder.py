"""Unit test for GaussianInteractiveDecoder forward, backward, and speed."""

from __future__ import annotations

import time

import pytest
import torch
import torch.nn.functional as F

from ifseg.feedforward.decoder import DecoderCfg, GaussianInteractiveDecoder


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gaussian_interactive_decoder_forward_backward_and_latency() -> None:
    device = torch.device("cuda")
    M = 100_000
    coord = torch.randn((M, 3), device=device) * 2.0
    feat = F.normalize(torch.randn((M, 768), device=device), dim=-1)
    qual = torch.rand((M, 5), device=device)
    c_coords = coord[:3]
    c_feats = feat[:3]
    c_labels = torch.tensor([1, 0, 1], device=device)
    ev = torch.rand((M, 3), device=device)

    dec = GaussianInteractiveDecoder(DecoderCfg()).to(device)
    logits = dec(coord, feat, qual, c_coords, c_feats, c_labels, evidence_2d=ev, has_2d=1.0)
    assert logits.shape == (M,)
    assert torch.isfinite(logits).all()

    # Check gradients flow cleanly
    loss = logits.mean()
    loss.backward()
    assert dec.logit_scale.grad is not None

    # Measure inference latency on 100k voxels
    dec.eval()
    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = dec(coord, feat, qual, c_coords, c_feats, c_labels, evidence_2d=None, has_2d=0.0)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[Decoder 100k voxels] latency = {ms:.2f} ms")
    assert ms < 100.0
