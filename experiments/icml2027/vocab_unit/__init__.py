"""Generated one-segment D2 head diagnostic. No runtime imports until run()."""

__all__ = ["run"]


def run(device):
    """Compare the native head and reusable CE scratch on an explicit device."""
    from .exercise import measure

    return measure(device)
