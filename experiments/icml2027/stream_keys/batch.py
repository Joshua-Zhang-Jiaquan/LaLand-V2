"""Offline oracle for a global lexical prompt and an initially empty local index.

The four local policies see only committed continuation IDs and their original
pre-emission codes. The caller supplies a causal native decoder trace. Dictionary
and fingerprint checks authenticate the entire offline input, but candidate
scores use only columns eligible at the query. Labels are read by observe only.
The stored addresses, features and codes are for private replay checks.
"""

from dataclasses import dataclass, replace

import numpy as np

from confirmation_training.binding import bind
from sketch_compose import compose
from sketch_index import Index, VOCAB, storage
from sketch_intervention import crop
from sketch_law import predict
import sketch_lexical
from sketch_local import FIELDS, LONG, PATHS, SMALL, Panel as _Panel, _check_forecast, _counts
from sketch_trial.addresses import Addresses, N, lookup, native_order
from sketch_trial.features import propose
from sketch_trial.projection import Transform, WIDTH, feedback, require
from sketch_trial.training import checksum

__all__ = ("build", "Panel", "PATHS")

# Bind only private function copies. The continuation crop has zero known
# columns on its first row, then one for every distinct accepted local ID.
_crop = bind(crop, SMALL=N)
_global = bind(lookup, Index=sketch_lexical.Index)


@dataclass(frozen=True)
class Panel(_Panel):
    """The eight laws include the GL override on row zero of GS, GF and GR.

    Proposals and addresses are keyed by GL, LL, LS, LF and LR. The global
    positions start at the prompt origin. Local positions start at the first
    continuation token, including position zero. The state codes and revised
    queries have length 256. Real contains the 256 x 64 clipped projections.
    """

    proposals: dict
    addresses: dict
    codes: np.ndarray
    revised: np.ndarray
    real: np.ndarray


def _local(words, codes, trace, mode, second):
    """Specialize lookup for len(words) == N, without a fabricated prefix."""
    top, lp = native_order(trace)
    width = {"L": 32, "S": 64, "F": 96, "R": 96}[mode]
    ids = np.empty((N, 15 + width), np.uint32)
    ids[:, :15] = top[:, :15]
    positions = np.empty((N, width), np.int32)
    lengths, agreement = np.empty_like(positions), np.empty_like(positions)
    counts, last = np.empty_like(ids), np.empty(ids.shape, np.int32)
    with Index(N) as index:
        for t, key in enumerate(codes):
            require(index.position == t, "wrong local cursor")
            first = index.lexical() if mode == "L" else index.first(key)
            pos = positions[t]
            pos[:first.size] = first.ravel()
            if width == 96:
                pos[64:] = index.second(key if mode == "F" else second[t]).ravel()
            require(pos.min() >= -1 and pos.max() < t, "uncommitted local address")
            live = pos >= 0
            old, prior, lengths[t], agreement[t] = index.evidence(pos, key)
            require(np.array_equal(old[live], words[pos[live]])
                    and np.array_equal(prior[live], codes[pos[live]]), "wrong local evidence")
            ids[t, 15:] = old
            if mode == "L":
                agreement[t].fill(0)
            counts[t], last[t] = index.stats(ids[t])
            require(last[t].max() < t, "future local occurrence")
            index.append(words[t], key)
        require(index.position == N and index.nbytes == storage(N), "incomplete local stream")
        cap = index.nbytes
    return Addresses(ids, positions, lengths, agreement, counts, last, top, lp, cap)


def _anchor(lexical, reader):
    """Use LL in place of the local semantic law at t=0 for composition only.

    LL and the local reader then cancel exactly on the 15 common native
    candidates. The first composed forecast has GL's support and scores.
    Preserve the original local forecasts for inspection.
    """
    a, b = lexical._batch, reader._batch
    require(a.ptr[1] == b.ptr[1] == 15 and all(
        np.array_equal(getattr(a, name)[:15], getattr(b, name)[:15])
        for name in ("words", "logp", "X")), "local evidence on the first row")
    overrides = {}
    for field in ("listed", "delta", "residual", "logz", "pred"):
        n = 15 if field in ("listed", "delta") else 1
        v = getattr(reader, field).copy()
        v[:n] = getattr(lexical, field)[:n]
        v.setflags(write=False)
        overrides[field] = v
    return replace(reader, **overrides)


def build(words, states, trace, transform, weights):
    """Return a Panel using the same GL trace and L/S/F/R heads as sketch_local.

    Only the final 256 states are projected. Earlier states, if supplied,
    are ignored. Call panel.observe(words, trace) separately after prediction.
    Work records logical array capacities and offline counts for this oracle.
    They do not estimate serial latency or live reader memory.
    """
    require(isinstance(words, np.ndarray) and not np.ma.isMaskedArray(words)
            and words.shape == (LONG,) and words.dtype == np.uint32 and words.max() < VOCAB,
            "wrong 16K lexical history")
    require(isinstance(states, np.ndarray) and not np.ma.isMaskedArray(states)
            and states.shape in ((SMALL, WIDTH), (N, WIDTH))
            and states.dtype in (np.uint16, np.float32), "wrong continuation states")
    require(isinstance(transform, Transform) and set(weights) == set("LSFR"), "invalid heads")
    for w in weights.values():
        checksum(w)

    base = {k: trace[k] for k in FIELDS}
    local, source = _crop(words, dict(**base, y=None, target=None))
    del source["y"], source["target"]
    require(source["nknown"][0] == 0, "nonempty local prompt")
    codes, real = transform.apply(states[-N:])
    proposals, addresses, paths = {}, {}, {}

    def add(name, ids, keys, r, retrieve, second=None):
        mode = name[1]
        raw = retrieve(ids, keys, r, mode, second)
        # Keep the original packed feature map, dictionary eligibility and
        # ranking rules. No upstream function or module globals are changed.
        pack = bind(propose, lookup=lambda *_: raw)
        p = pack(ids, keys, r, transform.frequency, mode, second)
        addresses[name], proposals[name] = raw, p
        paths[name] = predict(p.batch, weights[mode])

    for name in ("LL", "LS", "LF"):
        add(name, local, codes, source, _local)
    s = proposals["LS"]
    revised = feedback(real, s.batch.ptr, s.representative, codes, paths["LS"].listed)
    add("LR", local, codes, source, _local, revised)
    add("GL", words, np.broadcast_to(np.uint64(0), (LONG,)), base, _global)
    gl = paths["GL"]
    n = int(gl._batch.ptr[1])
    details = {}
    for mode in "SFR":
        name = "G" + mode
        effective = _anchor(paths["LL"], paths["L" + mode])
        law, details[name] = compose(gl, paths["LL"], effective)
        require(law._batch.ptr[1] == n and np.array_equal(law._batch.words[:n], gl._batch.words[:n])
                and np.array_equal(law.listed[:n], gl.listed[:n])
                and np.array_equal(law.delta[:n], gl.delta[:n])
                and all(getattr(law, k)[0] == getattr(gl, k)[0]
                        for k in ("pred", "residual", "logz", "scale", "adjustment")),
                "initial prediction differs from GL")
        paths[name] = law
    for law in paths.values():
        _check_forecast(law)
    require(tuple(paths) == PATHS, "missing forecast")
    work = dict(targets=N, local_bytes=addresses["LS"].cap, global_bytes=addresses["GL"].cap,
                projections=N, changed_codes=int((codes != revised).sum()),
                global_slots=int(proposals["GL"].postings.sum()),
                local_slots=int(proposals["LR"].postings.sum()),
                paths={k: _counts(f) for k, f in paths.items()}, composition=details)
    return Panel(paths, work, str(base["fingerprint"]), proposals, addresses, codes, revised, real)
