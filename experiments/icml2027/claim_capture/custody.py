"""Private custodian for one constructed confirmation row.

The caller authenticates the schedule and family membership with the complete
inventory. A single row can establish neither cohort balance nor provenance.
Only the prompts may cross to the evaluator. Keep the target with the custodian.
"""

from hashlib import sha256

import numpy as np
from claim_audit.protocol import TEXT_VOCAB, keys, tokens
from data import check
from evaluation import long_context as mem

_FIELDS = ("domain", "span", "depth", "source", "families", "seed", "kind", "split")
_CONDITIONS = ("intact", "removed", "updated", "unrelated_before", "unrelated_after")


def _array(x, shape):
    check(
        type(x) in (np.ndarray, np.memmap)
        and x.shape == shape
        and x.dtype == np.dtype("<u4")
        and int(x.max()) < TEXT_VOCAB,
        "invalid token array",
    )


def _source(doc, spec):
    keys(spec, _FIELDS)
    n, depth, seed = spec["span"], spec["depth"], spec["seed"]
    check(
        type(n) is int
        and n in mem.CAPS
        and type(depth) is int
        and 0 <= depth < 10
        and type(seed) is int
        and all(type(spec[k]) is str for k in ("domain", "kind", "split", "source", "families"))
        and spec["domain"] in mem.LANGUAGES
        and spec["kind"] == "constructed"
        and spec["split"] == "confirmation"
        and mem.is_hash(spec["source"])
        and mem.is_hash(spec["families"])
        and mem.CONDITIONS == _CONDITIONS,
        "invalid confirmation row",
    )
    identity = [mem.VERSION, "confirmation", spec["domain"], n, spec["source"], "binding"]
    check(seed == int(mem.digest(identity)[:8], 16), "wrong schedule seed")
    _array(doc, (n,))
    check(sha256(np.ascontiguousarray(doc)).hexdigest() == spec["source"], "wrong source")


def _distance(n, depth, gap):
    check(
        10 * gap // n == depth and (gap > 262144) == (n == 524288 and 5 <= depth <= 9),
        "wrong distance stratum",
    )


def _placement(n, depth, rng):
    """Invert the decile inequality and sample a rank among aligned starts."""
    # gap = n - 52 - start, with both ends of [lo, hi] inclusive.
    lo = (depth * n + 9) // 10
    hi = ((depth + 1) * n - 1) // 10
    first = max(1, (n - 52 - hi + 15) // 16)
    last = min((n - 193) // 16, (n - 52 - lo) // 16)
    check(first <= last, "empty placement")
    p = 16 * (first + int(rng.choice(last - first + 1)))
    later = 16 * ((p + n - 40) // 32)
    gap = n - 52 - p
    _distance(n, depth, gap)
    check(
        16 <= p < n - 192 and p + 32 <= later and later + 16 <= n - 40 and 0 < n - 52 - later < gap,
        "overlapping placement",
    )
    return p, later


def _selection(doc, rng):
    """Replay the first eligible selection, including rejected draws and byte matches."""
    raw = doc.tobytes()
    for _ in range(64):
        indices = rng.integers(len(doc), size=1024)
        values = sorted(set(doc[indices].tolist()))
        if len(values) < 28:
            continue
        selected = rng.choice(len(values), size=28, replace=False)
        ids = np.array([values[i] for i in selected], dtype="<u4")
        parts = (ids[:8], ids[8:12], ids[12:16], ids[16:24], ids[24:])
        if all(raw.find(part.tobytes()) < 0 for part in parts):
            return parts
    raise ValueError("no eligible selection")


def verify(doc, prompts, target, *, spec):
    """Raise ValueError on a changed source, intervention, order or target."""
    _source(doc, spec)
    n = spec["span"]
    _array(prompts, (5, n - 32))
    keys(target, ("prompt", "answer", "alternate", "fixed"))
    check(
        type(target["prompt"]) is str
        and target["prompt"] == sha256(np.ascontiguousarray(prompts)).hexdigest(),
        "wrong prompt commitment",
    )
    rng = np.random.default_rng(spec["seed"])
    p, later = _placement(n, spec["depth"], rng)
    key, answer, alternate, other, fixed = _selection(doc, rng)
    for name, part in (("answer", answer), ("alternate", alternate), ("fixed", fixed)):
        check(tokens(target[name], 4) == part.tolist(), "wrong selected target")

    # Compare disjoint slices covering the entire prompt, including every
    # unchanged token. No second prompt matrix or reference model is needed.
    same = np.array_equal
    original = np.concatenate((key, answer))
    update = np.concatenate((key, alternate))
    unrelated = np.concatenate((other, fixed))
    for name, row in zip(_CONDITIONS, prompts, strict=True):
        early = doc[p : p + 12] if name == "removed" else original
        changed = name in ("updated", "unrelated_after")
        late = update if changed else doc[later : later + 12]
        query = other if name in ("unrelated_before", "unrelated_after") else key
        check(
            same(row[:p], doc[:p])
            and same(row[p : p + 12], early)
            and same(row[p + 12 : p + 16], doc[p + 12 : p + 16])
            and same(row[p + 16 : p + 28], unrelated)
            and same(row[p + 28 : later], doc[p + 28 : later])
            and same(row[later : later + 12], late)
            and same(row[later + 12 : -8], doc[later + 12 : n - 40])
            and same(row[-8:], query),
            "intervention mismatch",
        )


def prepare(doc, *, spec):
    """Construct and check one private witness. The two outputs have separate owners."""
    _source(doc, spec)
    prompts, answers, p, later = mem.construct(np.asarray(doc), dict(spec))
    check(
        type(p) is int
        and type(later) is int
        and (p, later)
        == _placement(spec["span"], spec["depth"], np.random.default_rng(spec["seed"])),
        "changed constructor offsets",
    )
    check(type(answers) is tuple and len(answers) == 5, "wrong answer count")
    for answer in answers:
        _array(answer, (4,))
    check(
        np.array_equal(answers[0], answers[1]) and np.array_equal(answers[3], answers[4]),
        "changed paired answers",
    )
    _array(prompts, (5, spec["span"] - 32))
    target = dict(
        prompt=mem._digest(prompts),
        answer=answers[0].tolist(),
        alternate=answers[2].tolist(),
        fixed=answers[3].tolist(),
    )
    verify(doc, prompts, target, spec=spec)
    return prompts, target
