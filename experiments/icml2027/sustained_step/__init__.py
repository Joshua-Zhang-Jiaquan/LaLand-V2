"""Single-candidate generated D2 feasibility study. No launch or training credit."""


def run(device, emit, *, arithmetic=None):
    """Use the caller's existing process group. Emit completed updates on rank zero."""
    from .engine import execute

    return execute(device, emit, arithmetic=arithmetic)
