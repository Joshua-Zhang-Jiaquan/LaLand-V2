"""Reconcile S17 read-horizon reviews against the registered source and shared panel.

Only the worker can reproduce the bootstrap draws from private document scores.
The public check uses point identities, support, signs and counts. The earlier
shared panel used a different bootstrap seed.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys


SCREENS = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
SOURCE = "139e73720e91185de04a0d8e7662d6ef20f5f396a428ccbabb0d2e09a0e148e0"
PARENT = "d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0"
DOMAINS = ("english", "chinese", "math", "qa")
CELLS = ("FF", "RF", "FR", "RR", "S")
PRIMARY = "FF_minus_RF"
PAGE = ("FF_minus_FR", "RF_minus_RR", "lexical", "interaction")
OUTCOMES = ("wins", "losses", "ties")
COUNTS = (
    "changed_slots",
    "changed_blocks",
    "changed_documents",
    "both_slots_changed_blocks",
    "changed_without_far_blocks",
    "far_slots",
    "far_blocks",
    "both_slots_far_blocks",
    "far_documents",
    "lost_far_slots",
)
DRAWS = 10000


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def _need(ok, message="inconsistent read-horizon evidence"):
    if not ok:
        raise ValueError(message)


def _keys(row, names):
    _need(type(row) is dict and set(row) == set(names), "unexpected fields")


def _count(x):
    _need(type(x) is int and x >= 0, "invalid count")
    return x


def _number(x):
    _need(type(x) is float and math.isfinite(x), "expected a finite float")
    return x


def _close(x, y, tolerance=1e-11):
    _need(abs(x - y) <= tolerance, "inconsistent means")


def _point(row, documents, *, cell=False, conditional=False):
    _keys(row, ("estimate", "ci95", "valid_draws", *(() if cell else OUTCOMES)))
    n = _count(row["valid_draws"])
    if not cell:
        wins, losses, ties = (_count(row[k]) for k in OUTCOMES)
        _need(wins + losses + ties == documents)
    x, ci = row["estimate"], row["ci95"]
    if not documents:
        _need(conditional and n == 0 and x is None and ci is None)
        return 0.0
    _need(0 < n <= DRAWS and (conditional or n == DRAWS))
    _need(type(ci) is list and len(ci) == 2)
    lo, hi = map(_number, ci)
    _need(lo <= hi)
    _number(x)
    if cell:
        # At most 64 copies of any single nonnegative document in its stratum.
        _need(min(x, lo) >= 0 and hi <= 64 * x + 1e-11)
    elif ties == documents:
        _need(x == lo == hi == 0)
    elif not losses:
        _need(x > 0 and lo >= 0)
    elif not wins:
        _need(x < 0 and hi <= 0)
    if documents == 1:
        _close(x, lo)
        _close(x, hi)
    return x


def _paired_support(row, first, second):
    # On every paired draw -B <= A-B <= A for nonnegative losses.
    # The reversed order on the left also reverses the percentile.
    for j, value in enumerate(row["ci95"]):
        _need(-second[1 - j] - 1e-11 <= value <= first[j] + 1e-11)
        if not row["wins"]:
            _need(first[j] <= second[j] + 1e-11)
        if not row["losses"]:
            _need(second[j] <= first[j] + 1e-11)


def _geometry(group, n):
    counts = group["counts"]
    _keys(counts, (*COUNTS, "far_blocks_by_search"))
    for name in COUNTS:
        _count(counts[name])
    changed, far = counts["changed_blocks"], counts["far_blocks"]
    affected, distant = counts["changed_documents"], counts["far_documents"]
    for tag in ("changed", "far"):
        blocks, docs = counts[f"{tag}_blocks"], counts[f"{tag}_documents"]
        both = counts[f"both_slots_{tag}_blocks"]
        _need(docs <= n and docs <= blocks <= docs * 8 and both <= blocks)
        _need(counts[f"{tag}_slots"] == blocks + both)
    _need(counts["both_slots_far_blocks"] <= counts["both_slots_changed_blocks"])
    _need(0 <= affected - distant <= changed - far == counts["changed_without_far_blocks"])
    _need(counts["lost_far_slots"] == counts["far_slots"])
    by_search = counts["far_blocks_by_search"]
    _keys(by_search, CELLS[:-1])
    _need([_count(by_search[k]) for k in CELLS[:-1]] == [far, far, 0, 0])

    parts = group["conditional"]
    _keys(parts, ("affected", "unaffected"))
    for tag, blocks in (("affected", changed), ("unaffected", 8 * n - changed)):
        part = parts[tag]
        _keys(part, ("documents", "blocks", "tokens", "contrasts"))
        _need(_count(part["blocks"]) == blocks and _count(part["tokens"]) == blocks * 32)
        docs = _count(part["documents"])
        _need(docs <= n and docs <= blocks <= 8 * docs)
    _need(parts["affected"]["documents"] == affected)
    # Mixed documents contribute one to seven changed blocks. Far blocks
    # require a changed block, even on each of the mixed documents.
    full = n - parts["unaffected"]["documents"]
    mixed = affected - full
    _need(mixed >= 0 and mixed <= changed - 8 * full <= 7 * mixed)
    _need(far <= 8 * distant - max(0, distant - full))


def _group(group, n, parent, domain, error):
    _keys(group, ("documents", "blocks", "tokens", "cells", "contrasts", "counts", "conditional"))
    for k, number in (("documents", n), ("blocks", 8 * n), ("tokens", 256 * n)):
        _need(_count(group[k]) == number)
    _geometry(group, n)
    cells, metrics = group["cells"], group["contrasts"]
    _keys(cells, CELLS)
    values = {k: _point(cells[k], n, cell=True) for k in CELLS}
    for name, length in (("FF", "16384"), ("S", "4096")):
        original = parent[length]
        anchor = original["domains"][domain] if domain else original["full"]
        tolerance = 1e-11 + (error / 256 if name == "FF" else 0)
        _close(values[name], anchor["cells"]["lexical_neural"]["estimate"], tolerance)

    ff, rf, fr, rr, short = (values[k] for k in CELLS)
    targets = {
        PRIMARY: ff - rf,
        "FF_minus_FR": ff - fr,
        "FF_minus_RR": ff - rr,
        "FR_minus_RR": fr - rr,
        "RF_minus_RR": rf - rr,
        "interaction": (ff - rf) - (fr - rr),
        "linear": ((ff - rr) + (fr - rf)) / 2,
        "lexical": ((ff - rr) + (rf - fr)) / 2,
        "RR_minus_S": rr - short,
        "FF_minus_S": ff - short,
    }
    _keys(metrics, targets)
    for key, target in targets.items():
        _close(_point(metrics[key], n), target)
        if "_minus_" in key:
            left, right = key.split("_minus_")
            _paired_support(metrics[key], cells[left]["ci95"], cells[right]["ci95"])
    _close(
        math.fsum(metrics[k]["estimate"] for k in ("linear", "lexical", "RR_minus_S")),
        metrics["FF_minus_S"]["estimate"],
    )

    valid = []
    for label, part in group["conditional"].items():
        docs, tokens, rows = part["documents"], part["tokens"], part["contrasts"]
        _keys(rows, PAGE)
        for k in PAGE:
            row = rows[k]
            x = _point(row, docs, conditional=True)
            _need(row["valid_draws"] == rows["lexical"]["valid_draws"])
            if label == "unaffected":
                _need(row["ties"] == docs)
            else:
                # Identical pairs contribute zero. Conditioning changes the
                # denominator, leaving all signed document outcomes intact.
                _close(x * (tokens / group["tokens"]), metrics[k]["estimate"])
                _need(all(row[field] == metrics[k][field] for field in ("wins", "losses")))
                if tokens == group["tokens"]:
                    _need(row == metrics[k])
        valid.append(rows["lexical"]["valid_draws"])
        _need(docs < n or valid[-1] == DRAWS)
    _need(sum(valid) >= DRAWS)


def _pool(group, domains):
    def totals(row, parts, names):
        for name in names:
            _need(row[name] == sum(d[name] for d in parts), "domain count mismatch")

    totals(group["counts"], [d["counts"] for d in domains], COUNTS)
    for key in ("cells", "contrasts"):
        for name, row in group[key].items():
            parts = [d[key][name] for d in domains]
            _close(row["estimate"], math.fsum(p["estimate"] for p in parts) / 4)
            if key == "contrasts":
                totals(row, parts, OUTCOMES)
    for label, part in group["conditional"].items():
        subsets = [d["conditional"][label] for d in domains]
        totals(part, subsets, ("documents", "blocks", "tokens"))
        for name, row in part["contrasts"].items():
            points = [p["contrasts"][name] for p in subsets]
            totals(row, points, OUTCOMES)
            draws = [p["valid_draws"] for p in points]
            _need(max(draws) <= row["valid_draws"] <= sum(draws))
            if sum(v > 0 for v in draws) == 1:
                _need(row == points[draws.index(max(draws))])
            if part["tokens"]:
                mass = math.fsum(
                    p["tokens"] * p["contrasts"][name]["estimate"] for p in subsets if p["tokens"]
                )
                _close(row["estimate"], mass / part["tokens"])


def _read(path):
    _need(path.is_absolute() and path.resolve() == path and path.is_file(), "invalid review path")
    return path.read_bytes()


def _parent(source):
    raw = _read(SCREENS / "shared-text.json")
    _need(sha256(raw).hexdigest() == PARENT, "changed shared text aggregate")
    parent = json.loads(raw)
    native = parent["runs"]["native"]
    _need(digest(source) == SOURCE, "unexpected worker identity")
    _need(
        source["parent"] == PARENT
        and source["parent_source"] == native["source_sha256"]
        and source["parent_receipt"] == native["receipt"]
    )
    return parent["results"]


def verify(report):
    """Return the registered primary sign for restricting the additive read."""
    _keys(report, ("source", "receipt", "results", "checks"))
    parent = _parent(report["source"])
    seal = report["receipt"]
    _need(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal))
    _need(seal != report["source"]["parent_receipt"])
    checks = report["checks"]
    fixed = dict(documents=256, ordered_blocks=2048, matched_page_pairs=4096, tokens_per_arm=65536)
    _keys(
        checks, (*fixed, "unchanged_pairs", "max_total_error", "max_inactive_error", "parent_cost")
    )
    for k, v in fixed.items():
        _need(_count(checks[k]) == v)
    for name in ("max_total_error", "max_inactive_error"):
        _need(0 <= _number(checks[name]) <= 1e-7)
    cost = -parent["short_minus_full"]["cells"]["lexical_neural"]["estimate"]
    _need(_number(checks["parent_cost"]) == cost)

    results = report["results"]
    _keys(results, ("seed", "draws", "primary", "units", "overall", "domains", "crosscheck"))
    _need(_count(results["seed"]) == 20261230 and _count(results["draws"]) == DRAWS)
    _need(results["primary"] == PRIMARY and results["units"] == "nats per token")
    _keys(results["crosscheck"], ("primary", "decomposition"))
    _need(all(x is True for x in results["crosscheck"].values()))
    _keys(results["domains"], DOMAINS)
    groups = results["domains"]
    overall = results["overall"]
    for domain in DOMAINS:
        _group(groups[domain], 64, parent, domain, checks["max_total_error"])
    _group(overall, 256, parent, None, checks["max_total_error"])
    _pool(overall, list(groups.values()))
    _need(_count(checks["unchanged_pairs"]) == 2048 - overall["counts"]["changed_blocks"])
    _close(overall["contrasts"]["FF_minus_S"]["estimate"], cost, 1e-10)
    lo, hi = overall["contrasts"][PRIMARY]["ci95"]
    return "benefit" if lo > 0 else "harm" if hi < 0 else "unresolved"


def _checked(raw, expected):
    _need(sha256(raw).hexdigest() == expected, "unexpected review digest")
    report = json.loads(raw)
    _need(encode(report) == raw, "noncanonical review")
    verify(report)
    return report


def export(a, b, expected):
    """Require separate canonical reviews with the same independently pinned bytes."""
    raw = _read(a)
    _need(_read(b) == raw and not a.samefile(b), "reviews must be identical and distinct")
    return _checked(raw, expected)


def published(expected):
    return _checked(_read(SCREENS / "read-horizon.json"), expected)


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True, help="independently recorded review digest")
    parser.add_argument("--pair", type=Path, nargs=2, help="two absolute worker review paths")
    args = parser.parse_args()
    if args.pair:
        sys.stdout.buffer.write(encode(export(*args.pair, args.sha256)))
    else:
        print("S17 read-horizon aggregates verified, primary", verify(published(args.sha256)))


if __name__ == "__main__":
    main()
