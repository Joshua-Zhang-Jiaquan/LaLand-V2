"""Cross query addresses with scoring weights on the same frozen F2 pass."""

from hashlib import sha256

import numpy as np

from confirmation_training.binding import bind
from sketch_law import predict
from sketch_trial.addresses import N, columns, lookup
from sketch_trial.features import propose, revise
from sketch_trial.projection import require
from sketch_trial.training import checksum

WIDTH, SMALL = 16384, 4096


def _bits(x):
    require(isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype == np.uint64,
            "expected a vector of 64-bit keys")
    return np.unpackbits(x.astype("<u8", copy=False).reshape(-1, 1).view(np.uint8),
                         bitorder="little", axis=1)


def _fields(x):
    return np.roll(x, -8, axis=1).reshape(-1, 4, 16)


def key_table(x):
    """Four little-endian 12-bit effective addresses per request."""
    return (_fields(_bits(x))[:, :, :12] @ (1 << np.arange(12))).astype(np.uint16)


def placebo(original, revised):
    """Rotate the XOR mask within each table, preserving all table distances."""
    left, right = _bits(original), _bits(revised)
    require(left.shape == right.shape, "unaligned keys")
    delta = _fields(left ^ right)
    distances = delta[:, :, :12].sum(axis=2)
    delta[:, :, :12] = np.roll(delta[:, :, :12], 5, axis=2)
    changed = left ^ np.roll(delta.reshape(-1, 64), 8, axis=1)
    require(np.array_equal(_fields(changed ^ left)[:, :, :12].sum(axis=2), distances)
            and np.array_equal(_fields(changed)[:, :, 12:], _fields(right)[:, :, 12:]),
            "incorrect placebo")
    return np.packbits(changed, bitorder="little", axis=1).view("<u8").ravel()


def crop(words, trace):
    """Relabel the visible score columns. Keep all neural inputs at width 16K."""
    require(words.shape == (WIDTH,) and words.dtype == np.uint32, "invalid input history")
    full = columns(words, trace)
    w = words[-SMALL:]
    first = np.sort(np.unique(w[:-1], return_index=True)[1]).astype(np.int32)
    terms = w[first]
    src = full[terms]
    require((src >= 0).all(), "missing original score column")
    known = np.searchsorted(first, np.arange(SMALL-N, SMALL)).astype(np.int32)
    table = np.full((N, len(terms)), np.nan, dtype=np.float32)
    for i, n in enumerate(known):
        idx = src[:n]
        require((idx < trace["nknown"][i]).all(), "uncommitted source column")
        table[i, :n] = trace["dictionary"][i, idx]
        require(np.isfinite(table[i, :n]).all(), "missing score for an eligible word")
    # Whitelist fields to exclude any stale full-history statistics.
    r = {key: trace[key] for key in ("high", "pred", "top_id", "top_lp", "entropy", "target", "y")}
    r.update(first=first, words=terms, nknown=known, dictionary=table,
             fingerprint=sha256(w.astype("<u4", copy=False).tobytes()).hexdigest())
    columns(w, r)
    return w, r


def _requests(words, codes, real, trace, transform, weights, full):
    """Create all proposals and forecasts before observing a single outcome."""
    args = words, codes, trace, transform.frequency
    items = {k: propose(*args, k) for k in ("L", "S")}
    anchor = codes[-N:]
    revised = revise(items["S"], codes, real, weights["S"])
    addresses = {"F": anchor, "R": revised}
    if full:
        addresses["P"] = placebo(anchor, revised)
    positions = {}

    def instrument(*fields):
        raw = lookup(*fields)
        positions[label] = raw.positions
        return raw

    measured = bind(propose, lookup=instrument)
    for label, keys in addresses.items():
        items[label] = (measured(*args, "F") if label == "F" else measured(*args, "R", keys))
        require(np.array_equal(positions[label][:, :64], positions["F"][:, :64]),
                "first lookup differs")
    scores = {}
    for a, item in items.items():
        for b in (("F", "R") if full and a in addresses else (a,)):
            key = (a if a in "LS" else a + b) if full else a + "4"
            scores[key] = (item, predict(item.batch, weights[b]))
    return scores, addresses, positions


def _same_list(left, right):
    return np.fromiter((np.array_equal(left.words[left.ptr[i]:left.ptr[i+1]],
                                      right.words[right.ptr[i]:right.ptr[i+1]])
                        for i in range(N)), dtype=np.bool_, count=N)


def _audit(keys, positions, scores):
    tables = {k: key_table(v) for k, v in keys.items()}
    changed = tables["F"] != tables["R"]
    require(np.array_equal(changed, tables["F"] != tables["P"]), "different active tables")
    reads = {k: v[:, 64:].reshape(N, 4, 8) for k, v in positions.items()}
    for a, b in (("F", "R"), ("F", "P"), ("P", "R")):
        require(np.all((tables[a] != tables[b]) | np.all(reads[a] == reads[b], axis=2)),
                "same address yielded different postings")
    reached = np.any(reads["F"] != reads["R"], axis=2)
    items = {a: scores[a + "F"][0] for a in keys}
    support = ~_same_list(items["F"].batch, items["R"].batch)
    require(np.all(~support | reached.any(axis=1)), "candidate change without new postings")
    for a, b in (("F", "R"), ("F", "P"), ("P", "R")):
        same = np.all(reads[a] == reads[b], axis=(1, 2))
        for head in ("F", "R"):
            left, right = scores[a + head][1], scores[b + head][1]
            require(np.array_equal(left.pred[same], right.pred[same])
                    and np.array_equal(left.logz[same], right.logz[same]),
                    "same postings changed the prediction")
    active = changed.any(axis=1)
    stats = dict(targets=N, code_changes=int(np.sum(keys["F"] != keys["R"])),
                 key_changes=int(active.sum()), tables=changed.sum(axis=0).tolist(),
                 placebo_same_keys_on_active=int(np.sum(active &
                     np.all(tables["P"] == tables["R"], axis=1))),
                 table_posting_changes=reached.sum(axis=0).tolist(),
                 posting_changes=int(reached.any(axis=1).sum()),
                 candidate_changes=int(support.sum()),
                 occupied={k: int((v >= 0).sum()) for k, v in reads.items()})
    return active, reached.any(axis=1), stats


def run(words, states, trace, transform, weights, primary):
    """Return per-token matrices for local aggregation and address diagnostic totals.

    primary is the first return value of the registered sketch_trial.evaluate.evaluate.
    Never retain raw arrays in the public aggregate.
    """
    require(set(primary) == set(weights) == set("LSFR") and words.shape == (WIDTH,)
            and states.shape == (WIDTH, 640), "wrong study inputs")
    for theta in weights.values():
        checksum(theta)
    codes, real = transform.apply(states)
    current, keys, postings = _requests(words, codes, real, trace, transform, weights, True)
    w, r = crop(words, trace)
    short, _, _ = _requests(w, codes[-SMALL:], real, r, transform, weights, False)
    active, changed, stats = _audit(keys, postings, current)
    # Labels are used for evaluation only. All twelve predictions are fixed.
    loss, hit, flags = {}, {}, {}
    for k, (p, f) in {**current, **short}.items():
        obs, flags[k] = p.observe(f, w, r) if k in short else p.observe(f, words, trace)
        loss[k], hit[k] = obs.nll, obs.hit
        require(np.isfinite(obs.nll).all() and (obs.nll >= 0.).all()
                and obs.hit.dtype == np.bool_ and obs.hit.shape == (N,), "invalid forecast")
    for a, b in (("L", "L"), ("S", "S"), ("F", "FF"), ("R", "RR")):
        obs, group = primary[a]
        for left, right in ((obs.nll, loss[b]), (obs.hit, hit[b])):
            require(left.dtype == right.dtype and left.tobytes() == right.tobytes(),
                    "primary score did not replay")
        require(set(group) == set(flags[b]) and all(
            np.array_equal(group[k], flags[b][k]) for k in group), "primary group drift")
    for a, b, mask in (("F", "R", changed), ("F", "P", active), ("R", "P", active)):
        for head in ("F", "R"):
            for values in (loss, hit):
                require(values[a+head][~mask].tobytes() == values[b+head][~mask].tobytes(),
                        "divergence without new evidence")
    repeated, recent = flags["FF"]["repeated"], flags["F4"]["repeated"]
    require(np.all(~recent | repeated), "impossible history partition")
    groups = dict(early=repeated & ~recent, recent=recent, unseen=~repeated,
                  changed=active, postings=changed, found_f=flags["FF"]["offered"],
                  found_r=flags["RR"]["offered"])
    return loss, hit, groups, stats


def counts(records):
    """Pool the lookup counters. No keys, positions, words or document rows survive."""
    require(len(records) == 64 and all(row["targets"] == N for row in records),
            "require all documents")
    out = {}
    for k in ("targets", "code_changes", "key_changes", "posting_changes",
              "candidate_changes", "placebo_same_keys_on_active"):
        out[k] = sum(r[k] for r in records)
    for k in ("tables", "table_posting_changes"):
        out[k] = [sum(v) for v in zip(*(r[k] for r in records), strict=True)]
    out["occupied"] = {k: sum(r["occupied"][k] for r in records) for k in "FRP"}
    require(0 <= out["candidate_changes"] <= out["posting_changes"] <= out["key_changes"]
            <= out["code_changes"] <= out["targets"], "invalid counter ordering")
    return out
