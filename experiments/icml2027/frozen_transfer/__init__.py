"""Authenticated private P2 transfer arrays. The loader has no Torch dependency."""

import frozen_pairs

from .protocol import NAMESPACES, VIEWS, identity, need

__all__ = ["load", "NAMESPACES", "VIEWS"]

SCHEMA = {
    "raw": ("<f4", (1920, 2, 16, 16)),
    "pooled": ("<f4", (1920, 2, 16)),
    "bits": ("|u1", (1920, 2)),
    "labels": ("|u1", (1920,)),
}


def _check(arrays, audit):
    import numpy as np

    need(set(arrays) == set(SCHEMA), "incomplete transfer arrays")
    for key, (dtype, shape) in SCHEMA.items():
        x = arrays[key]
        need(
            type(x) is np.ndarray
            and x.dtype.str == dtype
            and x.shape == shape
            and x.flags.c_contiguous
            and np.isfinite(x).all(),
            "invalid transfer array",
        )
    bits = arrays["bits"]
    labels = arrays["labels"]
    need(
        (bits <= 1).all()
        and np.array_equal(bits[:, 0] == bits[:, 1], labels)
        and np.array_equal(labels, np.tile([1, 0, 0, 1], 480))
        and (bits[::4] == 0).all()
        and (bits[3::4] == 1).all(),
        "invalid bit or label order",
    )
    need(
        type(audit) is dict
        and set(audit) == {"quartets", "ordered_pairs", "max_error"}
        and type(audit["quartets"]) is int
        and audit["quartets"] == 480
        and type(audit["ordered_pairs"]) is int
        and audit["ordered_pairs"] == 1920
        and type(audit["max_error"]) is dict
        and set(audit["max_error"]) == {"no_memory", "permutation", "future"}
        and all(type(v) is float and 0 <= v <= 2e-5 for v in audit["max_error"].values()),
        "missing or failed transfer controls",
    )


def _storage(fn, **dependencies):
    # Only the pure assertion helper data.check is used by bind.
    from confirmation_training.binding import bind

    return bind(
        fn,
        SCHEMA=SCHEMA,
        _header=bind(frozen_pairs._header, SCHEMA=SCHEMA),
        _check=_check,
        **dependencies,
    )


def load(root, expected):
    """Check the external digest and all identities before exposing immutable arrays."""
    return _storage(frozen_pairs.load, identity=identity)(root, expected)


def _write(root, arrays, audit, proof):
    return _storage(frozen_pairs._write, load=load)(root, arrays, audit, proof)
