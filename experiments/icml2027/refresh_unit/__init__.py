"""A generated whole-row comparison. Importing the package performs no device work."""


def measure(device, rank):
    """Measure one selected odd rank independently, or run its tiny CPU parity mirror."""
    from ._study import run

    return run(device, rank)
