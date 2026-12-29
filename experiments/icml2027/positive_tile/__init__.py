"""Tiled reads over an immutable positive background. Import the tensor backend on demand."""

__all__ = ["TiledPrefix"]


def __getattr__(name):
    if name == "TiledPrefix":
        from .reader import TiledPrefix

        return TiledPrefix
    raise AttributeError(name)
