"""Registered secondary endpoints. Bootstrap intervals and seed-level tests have different roles."""

from itertools import product
import math
import numpy as np

from data import check
from evaluation import decision, long_context as memory
from .stages import CAPS


def sign_flip(effects, alternative):
    """Enumerate whole-seed swaps, preserving paired documents and ties under exchangeability."""
    check(
        alternative in ("greater", "less", "two-sided")
        and len(effects) in (1, 3)
        and all(math.isfinite(x) for x in effects),
        "unsupported secondary test",
    )
    observed = math.fsum(effects)

    def statistic(x):
        return abs(x) if alternative == "two-sided" else x if alternative == "greater" else -x

    extreme = 0
    for signs in product((-1, 1), repeat=len(effects)):
        value = math.fsum(x * s for x, s in zip(effects, signs, strict=True))
        extreme += statistic(value) >= statistic(observed)
    return extreme / (2 ** len(effects))


def _registered(lock):
    family = lock["secondary"]
    endpoints = lock["endpoints"]
    check(
        type(family) is list
        and type(endpoints) is list
        and [e["id"] for e in endpoints] == family
        and len(set(family)) == len(family)
        and all(type(k) is str and k.strip() for k in family)
        and lock["secondary_method"] == "whole-seed-sign-flip-v1"
        and lock["alpha"] == 0.05,
        "incomplete secondary registration",
    )
    unique = set()
    for item in endpoints:
        check(
            set(item) == {"id", "basis", "metric", "domain", "span", "far", "alternative"}
            and item["basis"] in decision.BASES
            and item["alternative"] in ("greater", "less", "two-sided")
            and type(item["far"]) is bool,
            "secondary fields",
        )
        metric, domain, n = item["metric"], item["domain"], item["span"]
        if metric == "causal":
            check(
                domain in (*decision.DOMAINS, "all") and n == 16384 and not item["far"],
                "causal endpoint",
            )
        else:
            check(
                metric in ("net_exact", *memory.FIELDS)
                and domain in (*memory.LANGUAGES, "all")
                and n in (*CAPS, None)
                and (not item["far"] or n == 524288),
                "memory endpoint",
            )
        key = (item["basis"], metric, domain, n, item["far"], item["alternative"])
        check(key not in unique, "repeated secondary endpoint")
        unique.add(key)
    return endpoints


def _extract(pairs, e):
    metric = e["metric"]
    language = metric == "causal"
    rows = []
    common = None
    for pair in pairs:
        arms = []
        for role in ("candidate", "control"):
            points = {}
            for r in pair[role]["language" if language else "memory"]:
                if e["domain"] not in ("all", r["domain"]) or e["span"] not in (None, r["span"]):
                    continue
                if e["far"] and r["gap"] <= memory.FAR:
                    continue
                if language:
                    points[(r["domain"], r["source"])] = r["long"]["nll"]
                else:
                    value = r["exact"] - r["removed"] if metric == "net_exact" else r[metric]
                    check(value is not None, "secondary routing unavailable")
                    points[(r["domain"], r["span"], r["depth"], r["source"])] = value
            ordered = sorted(points)
            if common is None:
                common = ordered
            check(common and common == ordered, "mismatched secondary observations")
            arms.append([points[k] for k in ordered])
        rows.append(np.column_stack(arms))
    return np.stack(rows), [k[:-1] for k in common]


def assess(comparisons, lock):
    """Called only after the primary panel identity and gate checks."""
    results = {}
    for e in _registered(lock):
        x, strata = _extract(comparisons[e["basis"]], e)
        # NLL uses an absolute decrease for the sign test. A relative ratio does
        # not simply change sign when exchanging numerator and denominator.
        if e["metric"] == "causal":
            x = x[:, :, ::-1]
        effect = decision.paired(x, strata)
        p = sign_flip(effect["by_seed"], e["alternative"])
        results[e["id"]] = dict(effect=effect, p=p, alternative=e["alternative"])
    adjusted = decision.holm({key: x["p"] for key, x in results.items()}, lock["secondary"])
    for name, item in results.items():
        item.update(p_holm=adjusted[name], reject=adjusted[name] <= lock["alpha"])
    return results


def per_length(pairs):
    """Separate recovery and region coverage by language, length and evidence distance."""
    out = {}
    for d in memory.LANGUAGES:
        rows = []
        for n in CAPS:
            e = dict(domain=d, span=n, far=False, metric="net_exact")
            values, strata = _extract(pairs, e)
            region = [
                np.mean(
                    [
                        r["region_hit"]
                        for r in p["candidate"]["memory"]
                        if r["domain"] == d and r["span"] == n
                    ]
                )
                for p in pairs
            ]
            row = dict(
                span=n,
                region_mean=float(np.mean(region)),
                region_by_seed=region,
                net_exact=decision.paired(values, strata),
            )
            if n == 524288:
                values, strata = _extract(pairs, dict(e, far=True))
                check(len(strata) == 100, "far stratum coverage")
                row["far"] = decision.paired(values, strata)
            rows.append(row)
        out[d] = rows
    return out
