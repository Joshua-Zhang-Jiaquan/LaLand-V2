"""Synthetic CPU cache feasibility for three standard single-pass controls."""

__all__ = ["Reader"]


def __getattr__(name):
    if name == "Reader":
        from .reader import Reader

        return Reader
    raise AttributeError(name)
