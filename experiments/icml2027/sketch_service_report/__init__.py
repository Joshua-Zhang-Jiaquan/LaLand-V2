"""Aggregate the paired one-thread CPU service screen."""

from .stats import CLOCKS, INDEX, PAIRS, PATHS, PHASES, summarize, validate
from .report import render

__all__ = ["summarize", "validate", "render", "PATHS", "INDEX", "CLOCKS", "PHASES", "PAIRS"]
