"""Reconcile paired S17 frequency aggregates without models or case records.

The public checks use identities and bounds on every shared draw. Only the
private reviewer can reproduce the bootstrap percentiles from document losses.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys


SCREENS = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
SOURCE = "e613fd148e4e16d554da14062421065c295e1da4fa86074c690ece1a98d027b1"
PARENT = "d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0"
INITIAL = {"4096": 0.00013896917602984615, "16384": 0.00014475427494531345}
DOMAINS = ("english", "chinese", "math", "qa")
ARMS = ("neural", "original", "guarded", "shuffle")
BASES = ("neural", "original", "shuffle")
ANCHORS = {"neural": "protected_neural", "original": "protected_copy"}
TOL = 1e-11


def encode(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def digest(x):
    return sha256(
        json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _need(ok, why="inconsistent frequency aggregate"):
    if not ok:
        raise ValueError(why)


def _keys(x, names):
    _need(type(x) is dict and set(x) == set(names), "unexpected fields")


def _count(x, limit):
    _need(type(x) is int and 0 <= x <= limit, "invalid count")
    return x


def _number(x):
    _need(type(x) is float and math.isfinite(x), "expected a finite float")
    return x


def _close(x, y, bound=0):
    _need(abs(x - y) <= TOL + bound, "inconsistent estimates or endpoints")


def _failures(blocks, slots, documents):
    _need(0 <= blocks <= documents * 8 and blocks <= sum(slots))
    _need(all(0 <= x <= 4 * blocks for x in slots), "impossible failure count")


def _precision(pair, n):
    _keys(pair, ("overall", "first_pair"))
    first, total = pair["first_pair"], pair["overall"]
    maps = ("native_vs_dense", "wide_vs_dense", "failed_slots")
    for row, docs in ((first, 2), (total, 256)):
        _keys(row, ("documents", "failed_blocks", "excess", *maps))
        _need(_count(row["documents"], docs) == docs)
        _need(0 <= _number(row["excess"]) <= 1e-10)
        for k in maps:
            _keys(row[k], ARMS)
        native, wide, slots = (row[k] for k in maps)
        for arm in ARMS:
            _need(0 <= _number(wide[arm]) <= 1e-10 and _number(native[arm]) >= 0)
            _need((_count(slots[arm], 32 * docs) > 0) == (native[arm] > 5e-5))
        _need(max(native.values()) <= native["neural"] + row["excess"] + 1e-15)
        _failures(_count(row["failed_blocks"], 8 * docs), slots.values(), docs)
    _need(first["failed_blocks"] == 15 and max(first["wide_vs_dense"].values()) < 2e-14)
    _need(
        all(abs(x - INITIAL[n]) < 1e-12 for x in first["native_vs_dense"].values()),
        "missing first-pair failure",
    )
    _need(first["excess"] <= total["excess"])
    for k in maps:
        _need(all(first[k][a] <= total[k][a] for a in ARMS))
    rest = [total["failed_slots"][a] - first["failed_slots"][a] for a in ARMS]
    _failures(total["failed_blocks"] - 15, rest, 254)
    for arm, count in zip(ARMS, rest):
        if not count:
            _need(first["native_vs_dense"][arm] == total["native_vs_dense"][arm])
    return {a: total["native_vs_dense"][a] + total["wide_vs_dense"][a] for a in ARMS}


def _counts(row):
    top, reverts = row["top"], row["reverts"]
    _keys(top, ARMS)
    _keys(reverts, ("guarded", "shuffle"))
    for x in reverts.values():
        _count(x, 8192)
    for cell in top.values():
        _keys(cell, ("hits", "wins", "losses", "changed"))
        for value in cell.values():
            _count(value, 8192)
    original = top["original"]["hits"]
    _need(top["original"]["changed"] == 0)
    for arm, x in top.items():
        win, loss, changed = x["wins"], x["losses"], x["changed"]
        _need(x["hits"] - original == win - loss and win <= 8192 - original and loss <= original)
        _need(win + loss <= changed <= 8192 - (original - loss))
        # A restored slot uses exactly the original dense distribution.
        _need(changed <= 8192 - reverts.get(arm, 0))


def _interval(x, change, lower, upper):
    _keys(x, ("change", "interval95"))
    _close(_number(x["change"]), change)
    ci = x["interval95"]
    _need(type(ci) is list and len(ci) == 2)
    lo, hi = map(_number, ci)
    _need(lower - TOL <= lo <= hi <= upper + TOL, "implausible interval")
    return ci


def _group(group, docs):
    _keys(group, ("tokens", "active_tokens", "inactive", "active", "all"))
    for field, size in (("tokens", 256 * docs), ("active_tokens", 32 * docs)):
        _need(_count(group[field], size) == size)
    idle = _number(group["inactive"])
    _need(idle > 0)
    for field in ("active", "all"):
        x = group[field]
        _keys(x, ("means", "guarded_minus"))
        means = x["means"]
        _keys(means, ARMS)
        _keys(x["guarded_minus"], BASES)
        _need(all(_number(v) > 0 for v in means.values()))
    active, full = group["active"], group["all"]
    means = active["means"]
    for a in ARMS:
        _close(full["means"][a], (means[a] + 7 * idle) / 8)
        _need(means[a] <= means["neural"] + math.log(2) + TOL)
    for a in BASES:
        # A document can appear at most 64 times. The half mixture retains
        # at least half of the neural probability of every target.
        high = math.log(2) if a == "neural" else 64 * means["guarded"]
        low = -64 * means[a]
        intervals = []
        for x, scale in ((active, 1), (full, 8)):
            change = x["means"]["guarded"] - x["means"][a]
            intervals.append(_interval(x["guarded_minus"][a], change, low / scale, high / scale))
        for before, after in zip(*intervals):
            _close(before / 8, after)


def _groups(row):
    return (row["overall"], *(row["domains"][d] for d in DOMAINS))


def _readout(result, evidence, precision):
    _keys(
        result,
        ("lengths", "draws", "seed", "short_minus_full", "primary_passed", "consider_generation"),
    )
    _need(_count(result["draws"], 10000) == 10000 and _count(result["seed"], 20261229) == 20261229)
    _keys(result["lengths"], INITIAL)
    eligible = True
    for n, row in result["lengths"].items():
        _keys(row, ("top", "max_dense_error", "reverts", "overall", "domains"))
        expected = max(evidence[n]["overall"][precision].values())
        _need(_number(row["max_dense_error"]) == expected)
        _counts(row)
        _keys(row["domains"], DOMAINS)
        overall, *parts = _groups(row)
        _group(overall, 256)
        for group in parts:
            _group(group, 64)
        _close(overall["inactive"], math.fsum(g["inactive"] for g in parts) / 4)
        for a in ARMS:
            for field in ("active", "all"):
                _close(
                    overall[field]["means"][a], math.fsum(g[field]["means"][a] for g in parts) / 4
                )
        means = overall["active"]["means"]
        for a in ARMS:
            # Every wrong top ID implies dense target probability at most one half.
            floor = (8192 - row["top"][a]["hits"]) / 8192 * math.log(2)
            _need(means[a] + expected + TOL >= floor)
        for a, reverted in row["reverts"].items():
            # The inverse-count tilt preserves each page total. Its largest
            # possible likelihood ratio on a changed slot is bounded by 1 + cap.
            _close(means[a], means["original"], math.log1p(int(n)) * (8192 - reverted) / 8192)
        effects = overall["all"]["guarded_minus"]
        eligible &= effects["neural"]["interval95"][1] <= 0.001
        eligible &= row["top"]["guarded"]["hits"] >= row["top"]["original"]["hits"]
    short, full = (result["lengths"][n]["overall"]["all"] for n in INITIAL)
    _keys(result["short_minus_full"], ARMS)
    for a in ARMS:
        s, f = short["means"][a], full["means"][a]
        _interval(result["short_minus_full"][a], s - f, -64 * f, 64 * s)
    passed = all(full["guarded_minus"][a]["interval95"][1] < 0 for a in ("original", "shuffle"))
    _need(
        result["primary_passed"] is passed
        and result["consider_generation"] is (passed and eligible)
    )


def _compare(native, wide, bounds, parent, evidence):
    for n, error in bounds.items():
        left, right = native["lengths"][n], wide["lengths"][n]
        _need(left["top"] == right["top"] and left["reverts"] == right["reverts"])
        ref = parent[n]
        for x, y in zip(_groups(left), _groups(right)):
            _need(x["inactive"] == y["inactive"])
            # Shared draws preserve a uniform pointwise bound at both percentiles.
            for a in ARMS:
                # At most the reported failures can exceed the original tolerance.
                observed = evidence[n]["overall"]
                fraction = min(1, observed["failed_slots"][a] / x["active_tokens"])
                limit = fraction * observed["native_vs_dense"][a] + (1 - fraction) * 5e-5
                _close(
                    x["active"]["means"][a],
                    y["active"]["means"][a],
                    limit + observed["wide_vs_dense"][a],
                )
            for a in BASES:
                left_ci = x["active"]["guarded_minus"][a]["interval95"]
                right_ci = y["active"]["guarded_minus"][a]["interval95"]
                for u, v in zip(left_ci, right_ci):
                    _close(u, v, error["guarded"] + error[a])
        for a, arm in ANCHORS.items():
            _close(left["overall"]["inactive"], ref["inactive"]["cells"][arm]["estimate"])
            for field, old, size in (("all", "full", 256), ("active", "active", 32)):
                _close(
                    left["overall"][field]["means"][a],
                    ref[old]["cells"][arm]["estimate"],
                    1e-7 / size,
                )
            for d in DOMAINS:
                _close(
                    left["domains"][d]["all"]["means"][a],
                    ref["domains"][d]["cells"][arm]["estimate"],
                    1e-7 / 256,
                )
    for a in ARMS:
        short = native["short_minus_full"][a]["interval95"]
        other = wide["short_minus_full"][a]["interval95"]
        for x, y in zip(short, other):
            _close(x, y, sum(b[a] for b in bounds.values()) / 8)
        if a in ANCHORS:
            ref = parent["short_minus_full"]["cells"][ANCHORS[a]]
            for x, y in zip(short, ref["ci95"], strict=True):
                _close(x, y, 2e-7 / 256)


def _read(path):
    _need(path.is_absolute() and path.resolve() == path and path.is_file(), "invalid review path")
    return path.read_bytes()


def verify(report):
    _keys(report, ("source", "receipt", "results"))
    source, seal = report["source"], report["receipt"]
    _need(digest(source) == SOURCE, "unexpected source")
    raw = _read(SCREENS / "shared-text.json")
    _need(sha256(raw).hexdigest() == PARENT == source["shared_digest"], "changed parent")
    parent = json.loads(raw)
    run = parent["runs"]["protected"]
    _need(
        source["shared_source"] == run["source_sha256"]
        and source["shared_receipt"] == run["receipt"]
    )
    _need(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal) and seal != run["receipt"])
    result = report["results"]
    _keys(
        result,
        (
            "native",
            "wide_active",
            "precision",
            "intervals_verified",
            "original_comparison_passed",
            "primary_passed",
            "consider_generation",
        ),
    )
    evidence = result["precision"]
    _keys(evidence, INITIAL)
    bounds = {n: _precision(evidence[n], n) for n in INITIAL}
    _need(_count(result["intervals_verified"], 128) == 128)
    # The reproduced first pair rules out an original precision pass.
    _need(result["original_comparison_passed"] is False, "lost original failure")
    native, wide = result["native"], result["wide_active"]
    _readout(native, evidence, "native_vs_dense")
    _readout(wide, evidence, "wide_vs_dense")
    _compare(native, wide, bounds, parent["results"], evidence)
    for k in ("primary_passed", "consider_generation"):
        _need(result[k] is (native[k] and wide[k]), "joint decision changed")
    return result["primary_passed"], result["consider_generation"]


def _checked(raw, expected):
    _need(sha256(raw).hexdigest() == expected, "unexpected review digest")
    report = json.loads(raw)
    _need(encode(report) == raw, "noncanonical review")
    verify(report)
    return report


def export(a, b, expected):
    raw = _read(a)
    _need(_read(b) == raw and not a.samefile(b), "reviews must be identical and distinct")
    return _checked(raw, expected)


def published(expected):
    return _checked(_read(SCREENS / "s17-frequency.json"), expected)


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    p.add_argument("--pair", nargs=2, type=Path)
    args = p.parse_args()
    if args.pair:
        sys.stdout.buffer.write(encode(export(*args.pair, args.sha256)))
    else:
        result = published(args.sha256)["results"]
        print("S17 frequency aggregate verified")
        for key in ("native", "wide_active"):
            print(
                key,
                "primary",
                result[key]["primary_passed"],
                "generation",
                result[key]["consider_generation"],
            )
        for n in INITIAL:
            count = result["precision"][n]["overall"]["failed_blocks"]
            print("Original precision comparison failed at", n, "on", count, "of 2048 blocks")


if __name__ == "__main__":
    main()
