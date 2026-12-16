"""Baseline adapters for Task 8 unified benchmark evaluation."""

from ifseg.baselines.flashsplat_adapter import FlashSplatBaseline
from ifseg.baselines.ludvig_adapter import LUDVIGBaseline
from ifseg.baselines.saga_adapter import SAGABaseline, train_saga_features

__all__ = [
    "FlashSplatBaseline",
    "LUDVIGBaseline",
    "SAGABaseline",
    "train_saga_features",
]
