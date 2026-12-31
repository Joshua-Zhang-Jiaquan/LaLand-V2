"""Training-only native versus cued retrieval, plus separate synthetic controls.

Only the original three pinned packets can enter run(). Evidence labels
are consumed after the ordered pairs and match flags have been frozen.
"""

import numpy as np
import torch

from bridge_probe import training as frozen
from confirmation_training.binding import bind
from contiguous_gate import coverage as base

from . import VERSION
from .lookup import _gate


def _probe(reads, native, pos, start):
    """Use the existing sparse runner's single match field as two private bits.

    Bit zero is a suffix match and bit one is a long match. Both must
    individually agree with the reference on each sampled cut. Only the
    private adapters consume this encoding. Public flags stay boolean.
    """
    selected = _gate(reads, native, pos, start)
    bits = selected.suffix_match.byte() | (selected.long_match.byte() << 1)
    return selected.ranking, selected.local_pair, bits, selected.redirected


_sparse = torch.no_grad()(bind(base.decide.__wrapped__, _gate=_probe))


def decide(x, pos, diagnostics=None):
    """Return native and gated pairs at sorted absolute page cuts on CPU."""
    info = {}
    result = _sparse(x, pos, info)
    if diagnostics is not None:
        bits = info.pop("remote_match")
        diagnostics.update(
            **info,
            native_pair=result[0],
            suffix_match=(bits & 1) != 0,
            long_match=(bits & 2) != 0,
            remote_match=bits != 0,
        )
    return result


def _reference(prefix):
    """Independent NumPy prefix lookup and direct enumeration of both tests."""
    native, former, local, suffix, redirect = base._reference(prefix)
    floor = max(0, 16 * (prefix.size // 256) - 240)
    query = prefix[-16:]
    windows = np.lib.stride_tricks.sliding_window_view(query, 8)
    long = False
    for p in native:
        if p >= floor:
            continue
        page = prefix[p * 16 : p * 16 + 15]
        spans = np.lib.stride_tricks.sliding_window_view(page, 8)
        if (spans[:, None, :] == windows[None, :, :]).all(-1).any():
            long = True
            break
    bits = int(suffix) + 2 * int(long)
    return native, native if long else former, local, bits, redirect and not long


def _record(task, support, cut, native, final, local, bits, redirect, checked):
    """Count both triggers and paired gains/losses against the original gate."""
    frozen._check(type(bits) is int and 0 <= bits <= 3 and redirect in (0, 1))
    r = base._record(task, support, cut, native, final, local, bool(bits), bool(redirect), checked)
    # With only a long cue the original policy would use the local pair.
    # No other row can change relative to that policy.
    comparison = frozen._record(task, support, local, final) if bits == 2 else None
    r.update(
        suffix_match=int(bool(bits & 1)),
        long_match=int(bool(bits & 2)),
        both_match=int(bits == 3),
        suffix_only=int(bits == 1),
        long_only=int(bits == 2),
        long_only_recovered=comparison["bridge_only"] if comparison else 0,
        long_only_lost=comparison["lexical_only"] if comparison else 0,
    )
    return r


def verify(observed, baseline):
    base.verify(observed, baseline)
    for tasks in observed.values():
        for r in tasks.values():
            frozen._check(
                r["kept_distant"] == r["suffix_only"] + r["long_only"] + r["both_match"]
                and r["suffix_match"] == r["suffix_only"] + r["both_match"]
                and r["long_match"] == r["long_only"] + r["both_match"]
                and r["long_only_recovered"] + r["long_only_lost"] <= r["long_only"]
            )


# Reuse the pinned manifests, hash validation, CPU batching, deterministic
# sample, support scoring and private-path handling without global patches.
measure = bind(base.measure, decide=_sparse, _reference=_reference, _record=_record)
_replay = bind(base._replay, measure=measure, verify=verify)
run = bind(base.run, _replay=_replay, VERSION=VERSION)
synthetic_geometry = bind(
    base.synthetic_geometry, decide=_sparse, _reference=_reference, _record=_record, VERSION=VERSION
)
main = bind(base.main, run=run, __doc__=__doc__)


if __name__ == "__main__":
    main()
