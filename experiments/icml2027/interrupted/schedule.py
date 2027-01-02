"""Fixed reciprocal interruption assignments and a post hoc overlap audit.

Inputs follow ordinary_backoff.score.roster order. Source authentication and
suffix identity are checked upstream. No input contents enter the schedule.
Only aggregate counts may be published. Keep the pair flags local.
"""

from collections import Counter
from hashlib import sha256
import json

import numpy as np

__all__ = ("plan", "validate", "audit")
SEED = 20270102
DIGEST = "f96d7a5bb9794f148a55ecf2a1a351644f98d057925f09edd2154bb752ad4fe8"
_OPEN = 12_288
_WIDTH = 16_384
_TAIL = 256
_MATCH = 32


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(splits, donors):
    payload = dict(seed=SEED, splits=splits, donors=donors)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("ascii")).hexdigest()


def validate(splits, donors, digest):
    """Check all invariants and the frozen order, returning the same three values."""
    _require(type(splits) is tuple and len(splits) == 120
             and all(type(s) is int and s in (0, 1) for s in splits), "invalid pair splits")
    _require(type(donors) is tuple and len(donors) == len(splits), "invalid donor schedule")
    for base in range(0, 120, 30):
        _require(sum(splits[base:base+30]) == 15, "unbalanced domain split")
    counts = Counter()
    for pair, row in enumerate(donors):
        _require(type(row) is tuple and len(row) == 22
                 and all(type(i) is int and 0 <= i < 240 for i in row)
                 and len(set(row)) == 22, "invalid donor list")
        _require(all(i // 60 == pair // 30 and i // 2 != pair
                     and splits[i // 2] != splits[pair] for i in row),
                 "donor outside the opposite domain half")
        counts.update(row)
    _require(all(counts[i] == 11 for i in range(240)), "unbalanced opening reuse")
    _require(type(digest) is str and digest == DIGEST == _digest(splits, donors),
             "assignment or order changed")
    return splits, donors, digest


def plan():
    """Return frozen split bits and ordered donor IDs indexed by recipient i // 2.

    Shuffle the 30 adjacent pairs in each domain first. In each direction,
    shuffle the opposite 30 openings, assign cyclic windows of 22 with
    stride two to recipient pairs in roster order, then independently
    shuffle each window. Each opening serves exactly 11 recipient pairs.
    Both partners and every control use the same ordered window.
    """
    rng = np.random.Generator(np.random.PCG64(SEED))
    splits = [None] * 120
    donors = [None] * 120
    for base in range(0, 120, 30):
        for j, pair in enumerate(rng.permutation(30).tolist()):
            splits[base + pair] = j // 15
    for base in range(0, 120, 30):
        pairs = range(base, base + 30)
        for side in (0, 1):
            recipients = [p for p in pairs if splits[p] == side]
            eligible = [i for p in pairs if splits[p] != side for i in (2*p, 2*p+1)]
            bank = rng.permutation(eligible).tolist()
            for rank, pair in enumerate(recipients):
                j = 2 * rank
                window = (bank + bank)[j:j+22]
                donors[pair] = tuple(rng.permutation(window).tolist())
    return validate(tuple(splits), tuple(donors), DIGEST)


def _openings(histories):
    """Group identical openings, verifying equal bytes on each digest match."""
    _require(type(histories) is tuple and len(histories) == 240, "expected 240 histories")
    groups = {}
    labels = []
    for i, ids in enumerate(histories):
        _require(type(ids) is np.ndarray and ids.dtype == np.dtype("<u4")
                 and ids.shape == (_WIDTH,) and int(ids.max()) < 248070,
                 "expected complete little-endian uint32 token histories")
        prefix = ids[:_OPEN]
        matches = groups.setdefault(sha256(prefix.tobytes()).digest(), [])
        if matches:
            _require(np.array_equal(prefix, histories[matches[0]][:_OPEN]),
                     "opening digest collision")
            _require(all(not np.array_equal(ids, histories[j]) for j in matches),
                     "duplicate full histories")
        matches.append(i)
        labels.append(matches[0])
    return labels


def _windows(ids):
    # Compare all 128 bytes exactly at uint32-aligned offsets. Each call
    # scans just one suffix or one opening, without a concatenation seam.
    raw = ids.tobytes()
    width = 4 * _MATCH
    for i in range(0, len(raw) - width + 1, 4):
        yield raw[i:i+width]


def _overlaps(domain):
    # Index at most 60 * 225 distinct suffix windows for one domain. A
    # Python integer is a bitset of recipients, including duplicate hits.
    targets = {}
    for i, ids in enumerate(domain):
        bit = 1 << i
        for key in _windows(ids[-_TAIL:]):
            targets[key] = targets.get(key, 0) | bit
    masks = []
    for ids in domain:
        mask = 0
        for key in _windows(ids[:_OPEN]):
            mask |= targets.get(key, 0)
        masks.append(mask)
    return masks


def audit(histories):
    """Return private donor-match pair flags and case-free integer counts.

    A match is any common contiguous 32-token sequence in the recipient's
    final 256 and a single opening's first 12,288 IDs. Each pair flag covers
    either suffix against its assigned 22 donors only. Opening identity
    and reciprocal or own matches are reported separately. They do not
    select histories, change flags or modify the frozen assignments.

    Duplicate openings count excess rows across the entire roster. The
    other duplicate counts count recipient pairs with at least one such
    collision. Duplicate full histories invalidate the input.
    """
    _, donors, _ = plan()
    labels = _openings(histories)
    flags = []
    metrics = dict(histories=240, pairs=120, duplicate_histories=0,
                   duplicate_openings=240-len(set(labels)), duplicate_mate_pairs=0,
                   duplicate_recipient_donor_pairs=0, duplicate_within_donor_pairs=0)
    for kind in ("own", "mate", "donor"):
        metrics[kind + "_overlap_histories"] = metrics[kind + "_overlap_pairs"] = 0
    for base in range(0, 240, 60):
        masks = _overlaps(histories[base:base+60])
        for j in range(0, 60, 2):
            i = base + j
            row = donors[i // 2]
            bank = {labels[k] for k in row}
            metrics["duplicate_mate_pairs"] += labels[i] == labels[i+1]
            metrics["duplicate_recipient_donor_pairs"] += (labels[i] in bank or labels[i+1] in bank)
            metrics["duplicate_within_donor_pairs"] += len(bank) < len(row)
            union = 0
            for k in row:
                union |= masks[k - base]
            for kind, left, right in (("own", masks[j], masks[j+1]),
                                      ("mate", masks[j+1], masks[j]),
                                      ("donor", union, union)):
                n = int(bool(left & (1 << j))) + int(bool(right & (2 << j)))
                metrics[kind + "_overlap_histories"] += n
                metrics[kind + "_overlap_pairs"] += n > 0
            flags.append(bool(union & (3 << j)))
    _require(len(flags) == 120 and sum(flags) == metrics["donor_overlap_pairs"],
             "inconsistent pair flags")
    return tuple(flags), metrics
