"""Synthetic frozen address intervention. No training path or automatic activation."""

from .frozen import Address, FrozenReader, KERNEL_SHA256
from .intervention import predict, score_slots

__all__ = ["Address", "FrozenReader", "KERNEL_SHA256", "predict", "score_slots"]
