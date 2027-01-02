"""Private identifiers for serial replay. Do not publish per-document receipts."""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

import sketch_clock as clock
from sketch_clock import audit
from sketch_trial import addresses
from sketch_trial.projection import SIGNS, Transform, require

# sha256sum of the ordered output of sha256sum on these registered sources.
_MODULES = """
sketch_clock/__init__.py sketch_clock/rows.py sketch_clock/audit.py
sketch_clock/tests/generated.py sketch_trial/projection.py sketch_trial/features.py
sketch_trial/addresses.py sketch_index/__init__.py sketch_law/__init__.py
sketch_features/__init__.py sketch_projection/__init__.py
sketch_index/index.cpp sketch_features/pack.cpp confirmation_training/binding.py
../hl-block200/data.py
""".split()
_REGISTERED = "1bf52d2e80c9eb8e69cbc728ae165cbc132702fd973c47de2b72965df234f59a"
_TRACE = "dictionary entropy first high nknown pred target top_id top_lp words y".split()
DOCUMENTS = 16
DOMAINS = ("English", "Chinese", "math", "QA")
ARMS = ("original", "projection", "features", "both")
MODES = ("S", "R")
CLOCKS = ("cpu", "thread", "wall")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def valid(s):
    return type(s) is str and bool(re.fullmatch("[0-9a-f]{64}", s))


def sources():
    root = Path(__file__).resolve().parent.parent
    h = sha256()
    for rel in _MODULES:
        path = (root / rel).resolve()
        if rel.endswith(".py"):
            key = "data" if rel.startswith("../") else rel[:-3].replace("/", ".").removesuffix(".__init__")
            require(Path(sys.modules[key].__file__).resolve() == path, "unexpected import location")
        h.update(f"{sha256(path.read_bytes()).hexdigest()}  {rel}\n".encode())
    require(h.hexdigest() == _REGISTERED, "registered source mismatch")
    files = ("__init__.py", "_proof.py", "report.py", "__main__.py", "DESIGN.md")
    own = {k: sha256((root / "sketch_speed" / k).read_bytes()).hexdigest() for k in files}
    return digest(dict(upstream=_REGISTERED, adapter=own))


def array(a):
    """Hash exact C-order bytes, preserving IEEE signs of zero and NaN payloads."""
    require(isinstance(a, np.ndarray) and not np.ma.isMaskedArray(a)
            and a.dtype.kind in "biuf", "expected numeric array")
    h = sha256()
    if a.flags.c_contiguous:
        h.update(memoryview(a).cast("B"))
    else:
        for i in range(0, len(a), 256):
            h.update(memoryview(np.ascontiguousarray(a[i:i+256])).cast("B"))
    return [a.dtype.str, list(a.shape), h.hexdigest()]


def identity(words, states, trace, transform, weights):
    """Bind the exact already authenticated inputs used by a primary request."""
    require(type(transform) is Transform, "need the original fitted transform")
    clock._validate(words, states, transform, weights, "S")
    require(words.max() < addresses.VOCAB, "invalid token")
    addresses.labels(words, trace)
    addresses.columns(words, trace)
    table = {k: array(trace[k]) for k in _TRACE}
    constants = [SIGNS, transform.center, transform.spread, transform.frequency]
    constants.extend(weights[k] for k in "LSFR")
    return dict(row=sha256(words.astype("<u4", copy=False).tobytes()).hexdigest(),
                suffix=sha256(words[-clock.N:].astype("<u4", copy=False).tobytes()).hexdigest(),
                trace=digest(table), states=digest(array(states)), fit=digest(list(map(array, constants))),
                state_bytes=states.nbytes, dictionary_bytes=trace["dictionary"].nbytes)


def projection_check(states, transform, guarded, optimized):
    """Separate untimed audit, including prompt codes absent from the Run."""
    h = sha256()
    eligible = 0
    for start in range(0, clock.LENGTH, clock.CHUNK):
        part = states[start:start+clock.CHUNK]
        if start < clock.PROMPT:
            eligible += int(optimized.eligible(part).sum())
        for left, right in zip(transform.apply(part, len(part)),
                               guarded.apply(part, len(part)), strict=True):
            require(array(left) == array(right), "different projection bytes")
            h.update(canonical(array(left)))
    return dict(eligible_prompt_rows=eligible, sha256=h.hexdigest())


def _pass(log):
    require(valid(log["candidate_sha256"]), "bad candidate checksum")
    return {k: (v if k == "candidate_sha256" else array(v)) for k, v in log.items()}


def receipt(name, run, args):
    # Pass the original transform even when the timed request used the guarded one.
    audit_result = clock.verify(run, *args)
    fields = {k: array(v) for k in run.__dataclass_fields__
              if isinstance((v := getattr(run, k)), np.ndarray)}
    first = _pass(run.first) if run.first is not None else None
    final = _pass(run.final)
    output = digest(dict(fields=fields, first=first, final=final))
    memory = {k: getattr(run, k) for k in run.__dataclass_fields__ if k.endswith("_bytes")}
    arrays = [getattr(run, k) for k in fields]
    for log in (run.first, run.final):
        if log is not None:
            arrays.extend(v for v in log.values() if isinstance(v, np.ndarray))
    memory["retained_arrays"] = sum(v.nbytes for v in arrays)
    return dict(arm=name, mode=run.mode, calls=run.calls, clocks=run.clocks,
                zero_ticks=run.zero_ticks, memory=memory, audit=audit_result, outcome=output,
                codes=fields["codes"][-1], first_pass=digest(first if first is not None else final))


def order(i):
    """Pairs of policies in four rotated implementation slots per document."""
    require(type(i) is int and 0 <= i < DOCUMENTS, "expected ordered document 0..15")
    b, d = divmod(i, 4)
    shift = (b+d) % 4
    out = []
    for k in range(4):
        j = (k+shift) % 4
        modes = MODES[::-1] if (b+d//2+j//2) % 2 else MODES
        out.extend((ARMS[j], mode) for mode in modes)
    return out
