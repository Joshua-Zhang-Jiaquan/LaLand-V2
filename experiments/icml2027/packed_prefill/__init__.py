"""Opt-in, generated CPU prefill for additive lexical research models."""


def prefill(m, ids, *, seeds=42, single="copy"):
    """Return a native Carry and integer byte counts for one aligned prefix."""
    from .reader import run

    return run(m, ids, seeds=seeds, single=single)
