"""Verify the public S30 interventions and paired S29 ordinary-text decomposition.

The four source identities are registered in ar_effect/README.md. Independent
reproduction of percentiles requires the private sums and ar_effect.reproduce.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys


SCREENS = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
SOURCES = {
    "4096": "abfef9c0fbf4b9444ce4d5c2edd1a105cf49ac14a23a263df5e0993504d7e126",
    "16384": "1671fc5f7d177c9f976eada51803e5b7d0dfcf118db2f751241819885a89de85",
    "base4096": "38b9aa43e1249f71f7745f1ef23b0d43225ba59a6e2e40a685194f2c0936808b",
    "base16384": "8fa0448cad273b6fe2a824bed48bae33e9b807ec6b033bcb13cc4ce6d6e6313d",
}
DOMAINS = ("english", "chinese", "math", "qa")
LENGTHS = ("4096", "16384")
RMS = ("plan_rms", "project_rms", "first_rms", "second_rms")
ARMS = ("bypass", "project", "one", "two")
ADJACENT = ("two_minus_one", "one_minus_project", "project_minus_bypass")
CONTRASTS = (*ADJACENT, "two_minus_project", "two_minus_bypass")
TERMS = (*ADJACENT, "bypass_minus_s29")
REFERENCE = ("s29", "two_minus_s29", *TERMS)
TOL = 1e-10


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def digest(value):
    body = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(body).hexdigest()


def _need(ok, message="inconsistent S30 text evidence"):
    if not ok:
        raise ValueError(message)


def _keys(obj, keys):
    _need(type(obj) is dict and set(obj) == set(keys), "unexpected text fields")


def _close(a, b):
    _need(abs(a - b) <= TOL, "paired scores disagree")


def _point(record, *, nonnegative=False):
    _keys(record, ("estimate", "ci95"))
    ci = record["ci95"]
    _need(type(ci) is list and len(ci) == 2)
    x, lo, hi = record["estimate"], *ci
    _need(all(type(v) is float and math.isfinite(v) for v in (x, lo, hi)) and lo <= hi)
    if nonnegative:
        # A draw includes at most 64 copies of any document in its stratum.
        _need(min(lo, x) >= 0 and hi <= 64 * x + TOL)
    return x, lo, hi


def _difference(delta, a, b, *, nonnegative):
    _close(delta[0], a[0] - b[0])
    if nonnegative:
        # Each paired draw obeys -B <= A-B <= A. Negation reverses quantiles.
        _need(-b[2] - TOL <= delta[1] <= a[1] + TOL)
        _need(-b[1] - TOL <= delta[2] <= a[2] + TOL)


def _cell(view, ref, documents, *, change):
    fields = ("documents", "tokens", "loss", "first")
    _keys(view, fields if change else (*fields, "rms"))
    _keys(ref, fields)
    for group in (view, ref):
        _need(type(group["documents"]) is int and group["documents"] == documents)
        _need(type(group["tokens"]) is int and group["tokens"] == 256 * documents)

    primary, base = {}, {}
    for key in ("loss", "first"):
        level, terms = view[key], ref[key]
        _keys(level, ("arms", "contrasts"))
        _keys(level["arms"], ARMS)
        _keys(level["contrasts"], CONTRASTS)
        _keys(terms, REFERENCE)
        for name, point in level["arms"].items():
            primary[key, name] = _point(point, nonnegative=not change)
        for name, point in level["contrasts"].items():
            a, b = name.split("_minus_")
            delta = primary[key, name] = _point(point)
            # The S30 worker subtracts directly from the published arm means.
            left, right = primary[key, a], primary[key, b]
            _need(delta[0] == left[0] - right[0], "inconsistent S30 depth contrast")
            _difference(delta, left, right, nonnegative=not change)

        for name, point in terms.items():
            base[key, name] = _point(point, nonnegative=(name == "s29" and not change))
        # These three contrasts are computed twice with the same draws. Allow
        # for a different summation order when comparing the paired intervals.
        for name in ADJACENT:
            for a, b in zip(primary[key, name], base[key, name], strict=True):
                _close(a, b)
        for arm in ("bypass", "two"):
            _difference(
                base[key, arm + "_minus_s29"],
                primary[key, arm],
                base[key, "s29"],
                nonnegative=not change,
            )
        _close(math.fsum(base[key, term][0] for term in TERMS), base[key, "two_minus_s29"][0])

    if not change:
        # Eight first slots are among the 256 loss terms in every draw.
        for points, names in ((primary, ARMS), (base, ("s29",))):
            for arm in names:
                loss, first = points["loss", arm], points["first", arm]
                _need(
                    loss[0] > 0 and all(x / 32 <= y + TOL for x, y in zip(first, loss, strict=True))
                )
        _keys(view["rms"], RMS)
        for name, point in view["rms"].items():
            primary["rms", name] = _point(point, nonnegative=True)
    return primary, base


def _panel(view, ref, *, change=False):
    for group in (view, ref):
        _keys(group, ("domains", "overall"))
        _keys(group["domains"], DOMAINS)
    rows = {d: _cell(view["domains"][d], ref["domains"][d], 64, change=change) for d in DOMAINS}
    rows["overall"] = _cell(view["overall"], ref["overall"], 256, change=change)
    for i, points in enumerate(rows["overall"]):
        for key, (mean, _, _) in points.items():
            _close(mean, math.fsum(rows[d][i][key][0] for d in DOMAINS) / 4)
    return rows


def _sign(report):
    full = report["results"]["lengths"]["16384"]["overall"]
    lo, hi = full["loss"]["contrasts"]["two_minus_one"]["ci95"]
    return "benefit" if hi < 0 else "harm" if lo > 0 else "unresolved"


def verify(report):
    """Check all 490 records and return the conditional sign of the second S30 update."""
    _keys(report, ("sources", "seals", "results"))
    for field in ("sources", "seals"):
        _keys(report[field], SOURCES)
    for part, pin in SOURCES.items():
        _need(digest(report["sources"][part]) == pin, "changed AR source")
        seal = report["seals"][part]
        _need(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal))
    _need(len(set(report["seals"].values())) == 4, "reused packet seal")

    data = report["results"]
    fields = ("seed", "draws", "lengths", "short_minus_full")
    _keys(data, (*fields, "decomposition"))
    ref = data["decomposition"]
    _keys(ref, fields)
    for table in (data, ref):
        _need(type(table["seed"]) is int and table["seed"] == 20261230)
        _need(type(table["draws"]) is int and table["draws"] == 10000)
        _keys(table["lengths"], LENGTHS)
    short, full = (_panel(data["lengths"][k], ref["lengths"][k]) for k in LENGTHS)
    delta = _panel(data["short_minus_full"], ref["short_minus_full"], change=True)
    for domain, parts in delta.items():
        for i, points in enumerate(parts):
            for key, point in points.items():
                _difference(
                    point,
                    short[domain][i][key],
                    full[domain][i][key],
                    nonnegative=key[1] in (*ARMS, "s29"),
                )
    for i, count in enumerate((310, 180)):
        _need(sum(len(row[i]) for panel in (short, full, delta) for row in panel.values()) == count)
    return _sign(report)


def _read(path):
    _need(path.is_absolute() and path.resolve() == path and path.is_file(), "invalid review path")
    return path.read_bytes()


def _checked(raw, expected):
    _need(sha256(raw).hexdigest() == expected, "AR review digest mismatch")
    report = json.loads(raw)
    _need(encode(report) == raw, "noncanonical review")
    verify(report)
    return report


def export(a, b, expected):
    """Accept only matching bytes from two distinct, canonical review paths."""
    raw = _read(a)
    _need(_read(b) == raw and not a.samefile(b), "distinct identical reviews required")
    return _checked(raw, expected)


def published(expected):
    return _checked(_read(SCREENS / "s30-ar-text.json"), expected)


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True, help="independently recorded review digest")
    parser.add_argument("--pair", type=Path, nargs=2, help="two absolute review paths for export")
    args = parser.parse_args()
    if args.pair:
        sys.stdout.buffer.write(encode(export(*args.pair, args.sha256)))
    else:
        print(
            "Verified S30 text aggregates with primary outcome",
            _sign(published(args.sha256)),
        )


if __name__ == "__main__":
    main()
