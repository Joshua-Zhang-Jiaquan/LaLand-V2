"""Optional one-row native packer for sketch_clock.rows.forecast."""

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np

from sketch_index import LIMIT, VOCAB
from sketch_law import Batch
from sketch_trial import features

__all__ = ["propose", "warm"]
CPP_SHA256 = "2a946624231081e57b02a23891648b5a808c43c8d175b32443a334263aa701ae"
_SCHEMA = "816664efcdb53464b0926382f4b484fe3e319c00ec3db1653ca1b060db79b297"
CXX = ("g++", "-std=c++17", "-O3", "-DNDEBUG", "-fno-fast-math", "-ffp-contract=off",
       "-Wall", "-Wextra", "-Werror", "-pedantic", "-fPIC", "-shared")


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_name("pack.cpp").read_bytes()
    if sha256(source).hexdigest() != CPP_SHA256:
        raise RuntimeError("unexpected native source")
    if (LIMIT != 524288 or VOCAB != 248070 or len(features.FEATURES) != 40 or
            sha256("\0".join(features.FEATURES).encode()).hexdigest() != _SCHEMA):
        raise RuntimeError("unexpected sketch schema")
    with TemporaryDirectory(prefix="sketch-features-") as tmp:
        folder = Path(tmp).resolve()
        output = folder / "pack.so"
        run([*CXX, "-x", "c++", "-", "-o", output], input=source, check=True,
            env=dict(os.environ, TMPDIR=str(folder)))
        # Hold the GIL while borrowing validated pointers to NumPy buffers.
        lib = ct.PyDLL(str(output))
    i, d, p = ct.c_int32, ct.c_double, ct.c_void_p
    lib.sketch_compact.argtypes = [i]*5 + [p]*16
    lib.sketch_expand.argtypes = [i]*3 + [d]*2 + [p]*6
    lib.sketch_compact.restype = lib.sketch_expand.restype = i
    return lib


def warm():
    """Check schema, compile the pinned source and bind once before timing."""
    _library()


def _view(a, dtype, shape=None):
    if not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a):
        raise TypeError("expected NumPy array")
    a = np.asarray(a)
    if a.dtype != dtype:
        raise TypeError("wrong dtype or byte order")
    if shape is None:
        if a.ndim != 1 or len(a) > VOCAB:
            raise ValueError("bad lookup dimensions")
    elif a.shape != shape:
        raise ValueError("wrong feature input shape")
    if not a.flags.c_contiguous or not a.flags.aligned:
        a = np.require(a, requirements=("C", "A"))
    return a


_ERRORS = {-1: "invalid candidate set", -2: "count mismatch", -3: "uncommitted score lookup",
           -4: "invalid or uncommitted evidence", -5: "unexpected posting or lexical code",
           -6: "nonfinite feature"}


def propose(data, native, frequency, t, cap, contextual):
    """Build the original Proposal and checked Batch from one committed prefix.

    The calling reader supplies authenticated index and native records. As in the
    serial reference, validate the full frequency vector only once per request.
    """
    ids, pos, _, exact, agree, count, last = data
    top, scores, entropy, rank, known = native
    if type(t) is not int and not isinstance(t, np.integer):
        raise TypeError("expected integral prefix length")
    if not 0 <= int(t) <= LIMIT or not isinstance(contextual, (bool, np.bool_)):
        raise ValueError("bad prefix or contextual flag")
    if len(features.FEATURES) != 40:
        raise ValueError("different feature schema")
    pos = _view(pos, np.int32)
    width = len(pos)
    if width > 96:
        raise ValueError("too many postings")
    size = 15 + width
    ids = _view(ids, np.uint32, (size,))
    exact = _view(exact, np.int32, (width,))
    agree = _view(agree, np.int32, (width,))
    count = _view(count, np.uint32, (size,))
    last = _view(last, np.int32, (size,))
    top = _view(top, np.uint32, (1, 16))
    scores = _view(scores, np.float64, (1, 16))
    entropy = _view(entropy, np.float64, (1,))
    rank = _view(rank, np.int32)
    known = _view(known, np.float32)
    frequency = _view(frequency, np.float64)

    lib = _library()
    words = np.empty(size, np.int32)
    rep = np.empty(size, np.int32)
    lp = np.empty(size, np.float64)
    meta = np.empty((size, 7), np.int32)
    logs = np.empty((size, 4), np.float64)
    totals = np.empty(3, np.int64)
    n = lib.sketch_compact(
        int(t), width, int(contextual), len(rank), len(known),
        ids.ctypes.data, pos.ctypes.data, exact.ctypes.data, agree.ctypes.data,
        count.ctypes.data, last.ctypes.data, top.ctypes.data, scores.ctypes.data,
        rank.ctypes.data, known.ctypes.data, words.ctypes.data, rep.ctypes.data,
        lp.ctypes.data, meta.ctypes.data, logs.ctypes.data, totals.ctypes.data)
    if not 15 <= n <= size:
        raise ValueError(_ERRORS.get(n, "invalid candidate count"))
    logs = logs[:n]
    np.log2(logs, out=logs)
    x = np.empty((n, 40), np.float32)
    status = lib.sketch_expand(
        n, int(contextual), len(frequency), float(scores[0, 0]), float(entropy[0]),
        words.ctypes.data, lp.ctypes.data, meta.ctypes.data, logs.ctypes.data,
        frequency.ctypes.data, x.ctypes.data)
    if status:
        raise ValueError(_ERRORS.get(status, "invalid features"))

    reserve = top[:, 15].astype(np.int32)
    law = Batch(np.array([0, n], np.int32), words[:n].copy(), lp[:n].copy(), x,
                top=top[:, 0].astype(np.int32), high=scores[:, 0],
                residual_top=reserve, residual_high=scores[:, 15])
    return features.Proposal(law, rep[:n].copy(), reserve, totals[:1],
                             totals[1:2], totals[2:], cap)
