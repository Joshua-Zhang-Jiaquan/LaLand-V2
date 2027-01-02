"""Pair-level inference for the registered, training-source distant-opening audit."""
from .check import verify
from .table import report

__all__ = ["aggregate", "verify", "report"]


def aggregate(domain_pairs, metadata):
    """Validate the complete private panel, then return a case-free public dictionary."""
    from .reduce import aggregate as reduce_panel
    return reduce_panel(domain_pairs, metadata)
