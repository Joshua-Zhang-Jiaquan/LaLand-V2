"""Check two S21 text reviews for export, or verify the pinned public aggregate.

Supply the SHA-256 recorded independently by the worker. The separate private
loop_effect.reproduce calculation checks the actual bootstrap percentiles.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from .generation import ARMS, CONTRASTS, SCREENS, digest, encode


# Registered worker identities in loop_effect/README.md.
SOURCES = {
    "4096": "6059421d690eb071b846d3868dc7172192dd1d056d989fbcffd6712cf5121f2e",
    "16384": "c168be964eee8d7b06a9ddb45d9d7f96d73613745e8a543edf02d648513fb4ab",
}
DOMAINS = ("english", "chinese", "math", "qa")
RMS = ("plan_rms", "project_rms", "first_rms", "second_rms")


def _need(ok):
    if not ok:
        raise ValueError("inconsistent S21 text evidence")


def _keys(obj, keys):
    _need(type(obj) is dict and set(obj) == set(keys))


def _point(record, *, nonnegative=False):
    _keys(record, ("estimate", "ci95"))
    ci = record["ci95"]
    _need(type(ci) is list and len(ci) == 2)
    x = record["estimate"]
    _need(all(type(v) is float and math.isfinite(v) for v in (x, *ci)))
    _need(ci[0] <= ci[1] and (not nonnegative or min(x, ci[0]) >= 0))
    return x


def _cell(cell, documents, change):
    fields = {"documents", "tokens", "loss", "first"}
    _keys(cell, fields if change else fields | {"rms"})
    _need(type(cell["documents"]) is int and cell["documents"] == documents)
    _need(type(cell["tokens"]) is int and cell["tokens"] == 256 * documents)
    points = {}
    for metric in ("loss", "first"):
        m = cell[metric]
        _keys(m, ("arms", "contrasts"))
        _keys(m["arms"], ARMS)
        _keys(m["contrasts"], CONTRASTS)
        for arm, record in m["arms"].items():
            points[metric, arm] = _point(record, nonnegative=not change)
        for name, record in m["contrasts"].items():
            after, before = name.split("_minus_")
            points[metric, name] = _point(record)
            _need(points[metric, name] == points[metric, after] - points[metric, before])
    if not change:
        # All eight first slots are included in the 256-token sum in each draw.
        for arm in ARMS:
            loss, first = (cell[k]["arms"][arm] for k in ("loss", "first"))
            _need(loss["estimate"] > 0)
            for a, b in zip(
                (loss["estimate"], *loss["ci95"]), (first["estimate"], *first["ci95"]), strict=True
            ):
                _need(b / 32 <= a + 1e-12)
        _keys(cell["rms"], RMS)
        for name, record in cell["rms"].items():
            points["rms", name] = _point(record, nonnegative=True)
    return points


def _panel(panel, *, change=False):
    _keys(panel, ("overall", "domains"))
    _keys(panel["domains"], DOMAINS)
    points = {d: _cell(panel["domains"][d], 64, change) for d in DOMAINS}
    points["overall"] = _cell(panel["overall"], 256, change)
    for key, x in points["overall"].items():
        _need(abs(x - math.fsum(points[d][key] for d in DOMAINS) / 4) < 1e-10)
    return points


def verify(report):
    """Check the entire case-free schema and return the registered primary sign."""
    _keys(report, ("sources", "seals", "results"))
    for field in ("sources", "seals"):
        _keys(report[field], SOURCES)
    for length, source in report["sources"].items():
        _need(digest(source) == SOURCES[length])
        seal = report["seals"][length]
        _need(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal))
    _need(len(set(report["seals"].values())) == 2)
    results = report["results"]
    _keys(results, ("seed", "draws", "lengths", "short_minus_full"))
    _need(type(results["seed"]) is int and results["seed"] == 20261230)
    _need(type(results["draws"]) is int and results["draws"] == 10000)
    levels = results["lengths"]
    _keys(levels, SOURCES)
    short, full = (_panel(levels[key]) for key in ("4096", "16384"))
    delta = _panel(results["short_minus_full"], change=True)
    for domain, points in delta.items():
        for key, x in points.items():
            _need(abs(x - (short[domain][key] - full[domain][key])) < 1e-10)
    _need(sum(len(row) for panel in (short, full, delta) for row in panel.values()) == 310)
    primary = levels["16384"]["overall"]["loss"]["contrasts"]["two_minus_one"]
    lo, hi = primary["ci95"]
    return "benefit" if hi < 0 else "harm" if lo > 0 else "unresolved"


def _read(path):
    _need(path.resolve() == path and path.is_file())
    return path.read_bytes()


def _checked(raw, expected):
    _need(sha256(raw).hexdigest() == expected)
    report = json.loads(raw)
    _need(encode(report) == raw)
    verify(report)
    return report


def export(a, b, expected):
    """Require two distinct canonical worker outputs with the same registered bytes."""
    raw = _read(a)
    _need(_read(b) == raw and not a.samefile(b))
    return _checked(raw, expected)


def published(expected):
    return _checked(_read(SCREENS / "s21-loop-text.json"), expected)


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--sha256", required=True, help="independently recorded text review digest")
    cli.add_argument("--pair", type=Path, nargs=2, help="two absolute review paths for export")
    args = cli.parse_args()
    if args.pair:
        sys.stdout.buffer.write(encode(export(*args.pair, args.sha256)))
    else:
        print("S21 text aggregates verified, primary", verify(published(args.sha256)))
