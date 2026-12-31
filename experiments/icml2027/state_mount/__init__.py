"""Offline mount staging only. There is no scheduler interface."""

from .operator import command, shared

__all__ = ["command", "shared"]
