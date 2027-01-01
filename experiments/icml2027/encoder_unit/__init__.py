"""Generated, single-device teacher comparison. No imports of the runtime at package load."""


def measure(device, rank):
    """Return a validated CPU mirror or a single even rank's H100 component record."""
    from .exercise import measure as run

    return run(device, rank)
