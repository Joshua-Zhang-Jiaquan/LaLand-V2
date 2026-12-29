"""Synthetic-only routing diagnostic. Import has no training or data side effects."""

from .index import PrefixIndex, Selection

__all__ = ["PrefixIndex", "Selection"]
