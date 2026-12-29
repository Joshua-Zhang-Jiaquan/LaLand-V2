"""Synthetic selective-copy diagnostics on an immutable pair."""

from .gate import apply, observe
from .receipts import frozen_rules

__all__ = ["apply", "observe", "frozen_rules"]
