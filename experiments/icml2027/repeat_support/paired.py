"""Prespecified paired contributions of shared and exclusive listed targets."""

import math

import numpy as np

from width_trial import _bootstrap, _DRAWS, _SEED
from . import BUCKETS, DOMAINS, READERS, _masks, _near, _need, summarize


PARTS = BUCKETS[:4]
CONTRASTS = (*PARTS, "both_minus_context_only")
METRICS = ("nats", "fraction")
LABELS = tuple((r, k, s) for r in READERS for k in METRICS for s in CONTRASTS)


def _vectors(loss, hit, listed, repeated):
    for reader in READERS:
        masks = _masks(repeated, listed[reader], listed["X"])
        for delta in (loss[reader] - loss["X"], hit["X"].astype(np.int8) - hit[reader]):
            pieces = []
            for key in PARTS:
                pieces.append(np.where(masks[key], delta, 0.).mean(axis=1))
            yield from pieces
            yield pieces[0] - pieces[2]


def _criteria(rows):
    verdicts = {}
    for metric in METRICS:
        by_key = {x["bucket"]: x for x in rows if x["reader"] == "R" and x["metric"] == metric}
        def direction(key):
            x = by_key[key]
            if x["descriptive"]:
                return 0
            lo, hi = x["simultaneous"]
            return int(lo > 0.) - int(hi < 0.)
        side = direction(CONTRASTS[-1])
        decision = "unresolved"
        if side == 1 and direction("both") == 1:
            decision = "scoring"
        if side == -1 and direction("context_only") == 1:
            decision = "access"
        verdicts[metric] = decision
    primary, secondary = (verdicts[m] for m in METRICS)
    verdicts["priority"] = primary if secondary in ("unresolved", primary) else "unresolved"
    return verdicts


def compare(loss, hit, listed, repeated):
    groups = summarize(loss, hit, listed, repeated)
    vectors = np.column_stack(tuple(_vectors(loss, hit, listed, repeated)))
    _need(vectors.shape == (64, 40) and np.isfinite(vectors).all())
    critical, effects = _bootstrap(vectors, len(LABELS))
    for label, row in zip(LABELS, effects, strict=True):
        r, k, s = label
        row.update(reader=r, metric=k, bucket=s)
        field = "net_contribution" if k == "fraction" else "loss_contribution"
        scope = groups["pooled"][r]
        value = (scope["both"][field] - scope["context_only"][field]
                 if s == CONTRASTS[-1] else scope[s][field])
        _near(row["mean"], value)
    stats = dict(critical=critical, seed=_SEED, draws=_DRAWS, documents=64, targets=16384,
                 effects=effects, decision=_criteria(effects))
    validate(stats)
    return stats


def validate(stats):
    _need((stats["documents"], stats["targets"], stats["seed"], stats["draws"])
          == (64, 16384, _SEED, _DRAWS))
    c, rows = stats["critical"], stats["effects"]
    _need(len(rows) == len(LABELS) and ((c is None) == all(e["descriptive"] for e in rows)))
    _need(c is None or (type(c) is float and math.isfinite(c) and c > 0))
    seen = {}
    for key, row in zip(LABELS, rows, strict=True):
        r, k, s = key
        _need((row["reader"], row["metric"], row["bucket"]) == key)
        _need(type(row["descriptive"]) is bool and set(row["domains"]) == set(DOMAINS))
        point, simultaneous = row["pointwise"], row["simultaneous"]
        _need(len(point) == len(simultaneous) == 2 and point[0] <= point[1])
        _need(all(type(x) is float and math.isfinite(x) for x in (
            *point, *simultaneous, row["mean"], row["sd"], *row["domains"].values())))
        _need(row["sd"] >= 0 and (row["descriptive"] or row["sd"] > 0))
        half = 0. if row["descriptive"] else c * row["sd"]
        _near(simultaneous[0], row["mean"] - half)
        _near(simultaneous[1], row["mean"] + half)
        _near(row["mean"], math.fsum(row["domains"].values()) / 4)
        if s == CONTRASTS[-1]:
            for d in DOMAINS:
                _near(row["domains"][d], seen[r, k, "both"][d] - seen[r, k, "context_only"][d])
        if k == "fraction":
            for value in row["domains"].values():
                _need(-1 <= value <= 1 and value * 4096 == round(value * 4096))
        seen[key] = row["domains"]
    _need(_criteria(rows) == stats["decision"])


def table(stats):
    validate(stats)
    d = stats["decision"]
    out = ["# Candidate overlap and the contextual gap", "",
           "Positive contributions favor full contextual X. Loss is in nats. Accuracy is in percentage "
           "points. Each contribution uses the full target count as denominator. The last comparison "
           "subtracts the contribution of X-only repeats from that of shared-list repeats.", "",
           f'R priority by loss is **{d["nats"]}**. By accuracy it is **{d["fraction"]}**. '
           f'The combined priority is **{d["priority"]}**.', "",
           "One joint 95% band covers all 40 effects. Fixed columns are descriptive. "
           "A search priority is a development decision. It does not identify a causal mechanism.", ""]
    for metric, name, scale in (("nats", "Nats", 1.), ("fraction", "Percentage points", 100.)):
        out += [f"## {name}", "", "| Reader | Repeated targets | Mean | Joint 95% | "
                "English | Chinese | math | QA |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in stats["effects"]:
            if row["metric"] != metric:
                continue
            lo, hi = (x * scale for x in row["simultaneous"])
            band = "Fixed" if row["descriptive"] else f"[{lo:+.6f}, {hi:+.6f}]"
            values = " | ".join(f'{scale * row["domains"][s]:+.6f}' for s in DOMAINS)
            out.append(f'| {row["reader"]} | {row["bucket"].replace("_", " ")} | '
                       f'{scale * row["mean"]:+.6f} | {band} | {values} |')
        out.append("")
    return "\n".join(out)
