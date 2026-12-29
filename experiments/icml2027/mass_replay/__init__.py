"""A CPU-only hybrid background. Do not import the tensor runtime for an evidence review."""

__all__ = ["Adaptive"]


def __getattr__(name):
    if name == "Adaptive":
        from .reader import Adaptive

        return Adaptive
    raise AttributeError(name)
