"""Load numerical dependencies only when a caller requests the scorer."""

__all__ = ("PLAN", "PARENT", "PAIR", "CAPTURE", "NAMESPACES", "VIEWS", "HEADS",
           "fits", "indices", "view", "decision", "measure")


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import score
    return getattr(score, name)
