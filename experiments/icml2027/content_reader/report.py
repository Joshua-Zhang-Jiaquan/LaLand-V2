"""Reconstruct anonymous aggregates from development-only score records."""

import hashlib
import json
import math
import re

import numpy as np

from data import check
from evaluation import development as dev, lexical as audit, linked
from .panel import CONDITIONS, MODES, SCOPES

VERSION = "frozen-content-development-v1"
DRAWS = 10000


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def hex_id(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def ordered(parts):
    world = len(parts)
    check(
        world
        and sorted(p["rank"] for p in parts) == list(range(world))
        and all(p["world"] == world for p in parts),
        "missing scoring shard",
    )
    outputs = {}
    for section in ("linked", "bindings", "language"):

        def key(row):
            i = row["identity"] if section == "bindings" else row
            return dev.DOMAINS.index(i["domain"]), i["id"]

        outputs[section] = sorted((r for p in parts for r in p[section]), key=key)
    return outputs


def panels(raw):
    return digest(
        {
            "linked": [(r["domain"], r["id"], r["task"], r["fingerprint"]) for r in raw["linked"]],
            "bindings": [r["identity"] for r in raw["bindings"]],
            "language": [(r["domain"], r["id"], r["source"], r["suffix"]) for r in raw["language"]],
        }
    )


def paired(records, groups, measurements):
    """Each record is one whole document. Keep task and language strata fixed."""
    count = len(records) // groups
    check(len(records) == groups * count and count > 0, "invalid resampling groups")
    draw = np.random.default_rng(42).integers(0, count, size=(groups, DRAWS, count))
    features = np.asarray([measurements(r) for r in records], dtype=object)
    out = {}
    for key in features[0]:
        xy = np.asarray([f[key] for f in features], dtype=np.float64).reshape(groups, count, 2)
        check(np.isfinite(xy).all() and (xy[..., 1] > 0).all(), "invalid paired measures")
        z = xy.sum((0, 1))
        values = xy[np.arange(groups)[:, None, None], draw].sum((0, 2))
        out[key] = dict(
            estimate=float(z[0] / z[1]),
            ci95=np.quantile(values[:, 0] / values[:, 1], (0.025, 0.975)).tolist(),
        )
    return out


def _answer(row, method, *, stale=False):
    n = row["tokens"]
    check(
        type(n) is int and n in (3, 4) and 2 <= row["valid_candidates"] <= audit.BUDGET[method],
        "invalid answer dimensions",
    )
    check(
        0 <= row["standalone_active"] <= n
        and row["target_supported"] in (0, 1)
        and row["standalone_exact"] in (0, 1)
        and row["standalone_exact"] <= row["target_supported"]
        and (not row["standalone_exact"] or row["standalone_active"] == n)
        and 0 <= row["mean_gate"] <= 1,
        "invalid standalone count",
    )
    for name in MODES:
        r = row[name]
        expected = {"first_nll", "causal_nll", "masked_nll", "exact", "first"}
        check(
            set(r) == expected | ({"stale"} if stale else set())
            and all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in r.values())
            and all(r.get(k, 0) in (0, 1) for k in ("first", "exact", "stale")),
            "invalid answer score",
        )


def _pooled(rows):
    n = len(rows)
    tokens = sum(r["tokens"] for r in rows)
    out = dict(
        queries=n,
        tokens=tokens,
        standalone_active_slots=sum(r["standalone_active"] for r in rows),
        standalone_exact=sum(r["standalone_exact"] for r in rows),
        target_supported=sum(r["target_supported"] for r in rows),
        mean_gate=sum(r["mean_gate"] * r["tokens"] for r in rows) / tokens,
    )
    for name in MODES:
        out[name] = dict(
            exact=sum(r[name]["exact"] for r in rows),
            first=sum(r[name]["first"] for r in rows),
            first_nll=sum(r[name]["first_nll"] for r in rows) / n,
            **{
                k: sum(r[name][k] * r["tokens"] for r in rows) / tokens
                for k in ("causal_nll", "masked_nll")
            },
        )
        if "stale" in rows[0][name] and all("stale" in r[name] for r in rows):
            out[name]["stale"] = sum(r[name]["stale"] for r in rows)
    return out


def _delta(rows):
    output = {}
    for name in ("frozen", "learned_head_off"):
        for key in ("exact", "first", "first_nll", "causal_nll", "masked_nll"):
            weighted = key in ("causal_nll", "masked_nll")
            denom = sum(r["tokens"] if weighted else 1 for r in rows)
            total = sum(
                (r[name][key] - r["learned"][key]) * (r["tokens"] if weighted else 1) for r in rows
            )
            output[name + "_minus_learned_" + key] = (total, denom)
    return output


def _linked(records, method):
    # Reuse the release checker for all document identities, the evidence
    # inventory and the 1,999 answer positions, with no oracle interventions.
    part = dict(
        rank=0,
        world=1,
        split="development",
        decoder="diffusion",
        protocol=linked.VERSION,
        panel=dev.PANEL,
        tokenizer=dev.TOKENIZER,
        region_metric=audit.REGION[method],
        records=records,
        head_off=True,
        oracle=False,
    )
    verified = audit.linked_aggregate([audit._mark(part, method)])
    for doc in records:
        for row in doc["answers"]:
            _answer(row, method, stale=doc["task"] == "update")

    def summary(docs):
        rows = [r for d in docs for r in d["answers"]]
        complete = [r for r in rows if r["selected"] == r["pages"]]
        return dict(
            all=_pooled(rows),
            first_query=_pooled([d["answers"][0] for d in docs]),
            complete_pair=_pooled(complete) if complete else None,
        )

    strata = sorted(
        records,
        key=lambda d: (linked.LANGUAGES.index(d["domain"]), linked.TASKS.index(d["task"]), d["id"]),
    )
    return dict(
        documents=len(records),
        bindings=verified["bindings"],
        coverage=verified["coverage"],
        overall=summary(records),
        tasks={t: summary([d for d in records if d["task"] == t]) for t in linked.TASKS},
        languages={t: summary([d for d in records if d["domain"] == t]) for t in linked.LANGUAGES},
        paired=paired(strata, 8, lambda d: _delta(d["answers"])),
    )


def _bindings(records, method):
    expected = [(d, j) for d in dev.DOMAINS[:2] for j in range(20)]
    check(
        [(r["identity"]["domain"], r["identity"]["id"]) for r in records] == expected,
        "incomplete binding inventory",
    )
    for doc in records:
        info = doc["identity"]
        check(
            set(doc["scores"]) == set(CONDITIONS)
            and 0 <= info["page"] < 1021
            and info["offset"] == info["id"] % 4 + 1
            and all(
                hex_id(info[key])
                for key in ("source", "shifted", "background", "target", "earlier")
            ),
            "inconsistent binding identity",
        )
        for key, row in doc["scores"].items():
            _answer(row, method, stale=key == "latest")
            check(row["tokens"] == 4, "binding length")
            if key in ("original", "source_shift", "query_earlier"):
                check(0 <= row["reply_first"] <= row["hit"] <= 1, "invalid selected page count")
        check(
            doc["scores"]["original"]["same_pair_shift_exact"] in (0, 1)
            and doc["scores"]["query_earlier"]["same_pair"] in (0, 1),
            "missing shift control",
        )

    def summary(docs):
        result = {}
        for condition in CONDITIONS:
            rows = [r["scores"][condition] for r in docs]
            values = _pooled(rows)
            for key in ("hit", "reply_first", "same_pair_shift_exact", "same_pair"):
                if key in rows[0]:
                    values[key] = sum(r[key] for r in rows)
            result[condition] = values
        result["exact_minus_removed"] = {
            k: result["original"][k]["exact"] - result["removed"][k]["exact"] for k in MODES
        }
        return result

    def contrasts(d):
        scores = d["scores"]
        out = {n + "_" + k: v for n in CONDITIONS for k, v in _delta([scores[n]]).items()}
        for name in MODES:
            for case in ("source_shift", "query_earlier"):
                out[case + "_minus_original_" + name + "_exact"] = (
                    scores[case][name]["exact"] - scores["original"][name]["exact"],
                    1,
                )
        return out

    return dict(
        documents=len(records),
        overall=summary(records),
        languages={
            d: summary([r for r in records if r["identity"]["domain"] == d])
            for d in dev.DOMAINS[:2]
        },
        paired=paired(records, 2, contrasts),
    )


def _language(records):
    expected = [(d, j) for d in dev.DOMAINS for j in range(64)]
    check([(r["domain"], r["id"]) for r in records] == expected, "incomplete language inventory")
    lengths = ("short", "long")
    metrics = ("nll", "accuracy", "masked")
    for r in records:
        check(hex_id(r["source"]) and hex_id(r["suffix"]), "invalid language provenance")
        for length in lengths:
            part = r[length]
            check(set(part) == set(SCOPES), "missing language controls")
            for key, n in zip(SCOPES, (256, 32, 224), strict=True):
                section = part[key]
                check(section["tokens"] == n and 0 <= section["active"] <= n, "suffix count")
                for mode in MODES:
                    x = section[mode]
                    check(
                        set(x) == set(metrics)
                        and all(math.isfinite(t) and t >= 0 for t in x.values())
                        and x["accuracy"] <= 1,
                        "invalid language metric",
                    )
            check(
                part["all"]["active"] == part["trained"]["active"]
                and part["untrained"]["active"] == 0
                and part["untrained"]["learned"] == part["untrained"]["frozen"],
                "untrained destination controls changed",
            )
            for name in MODES:
                for k in metrics:
                    expected_value = (part["trained"][name][k] + 7 * part["untrained"][name][k]) / 8
                    check(
                        math.isclose(
                            expected_value, part["all"][name][k], abs_tol=2e-6, rel_tol=2e-6
                        ),
                        "suffix groups do not sum to the total",
                    )

    def aggregate(rows):
        out = {}
        for length in lengths:
            out[length] = {}
            for key in SCOPES:
                pieces = [r[length][key] for r in rows]
                out[length][key] = dict(
                    tokens=sum(x["tokens"] for x in pieces),
                    active=sum(x["active"] for x in pieces),
                    **{
                        m: {k: sum(x[m][k] for x in pieces) / len(pieces) for k in metrics}
                        for m in MODES
                    },
                )
        return out

    def contrast(r):
        return {
            f"{length}_{key}_{name}_minus_learned_{metric}": (
                r[length][key][name][metric] - r[length][key]["learned"][metric],
                1,
            )
            for length in lengths
            for key in SCOPES
            for name in MODES[1:]
            for metric in ("nll", "masked")
        }

    return dict(
        documents=len(records),
        overall=aggregate(records),
        domains={d: aggregate([r for r in records if r["domain"] == d]) for d in dev.DOMAINS},
        paired=paired(records, 4, contrast),
    )


def summarize(raw, method):
    check(
        set(raw) == {"linked", "bindings", "language"} and method in audit.BUDGET,
        "unexpected development records",
    )
    return dict(
        split="development",
        protocol=VERSION,
        panel=dev.PANEL,
        tokenizer=dev.TOKENIZER,
        paired_inputs=panels(raw),
        draws=DRAWS,
        exploratory=True,
        linked=_linked(raw["linked"], method),
        bindings=_bindings(raw["bindings"], method),
        language=_language(raw["language"]),
    )
