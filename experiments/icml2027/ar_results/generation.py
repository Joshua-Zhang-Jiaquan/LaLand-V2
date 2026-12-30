"""Verify or export the aggregate S30 autoregressive depth comparison.

The public margins bound paired outcomes. Only the sealed document review
can reconstruct the specific bootstrap draws and certify the raw transitions.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from loop_results import generation as common
from loop_results.generation import ARMS, CONTRASTS, GROUPS, METRICS, SCREENS, digest, encode

SOURCE = "724c379e1c458a3952d175a42ad0ffa7dd37dc1abf6acc03711fcd9e2134de2a"
PUBLIC = SCREENS / "s30-ar-generation.json"
LANGUAGES = ("english", "chinese")
TASKS = ("span", "related", "math", "update")
NET = "intact_minus_removed"


def _need(condition):
    if not condition:
        raise ValueError("inconsistent S30 generation evidence")


def _keys(obj, fields):
    _need(type(obj) is dict and set(obj) == set(fields))


def _values(entry):
    return (entry["estimate"], *entry["ci95"])


def _cell(row, docs, queries, tokens, net):
    _keys(row, ("documents", "queries", "tokens", "loss", *METRICS))
    for name, n in (("documents", docs), ("queries", queries), ("tokens", tokens)):
        _need(type(row[name]) is int and row[name] == n)
    for metric in ("loss", *METRICS):
        m = row[metric]
        _keys(m, ("arms", "contrasts"))
        _keys(m["arms"], ARMS)
        _keys(m["contrasts"], CONTRASTS)
        for column, entries in m.items():
            for entry in entries.values():
                _keys(entry, ("estimate", "ci95"))
                _need(type(entry["ci95"]) is list and len(entry["ci95"]) == 2)
                point, lo, hi = _values(entry)
                _need(all(type(x) is float and math.isfinite(x) for x in (point, lo, hi)))
                _need(lo <= point + 1e-12 and point <= hi + 1e-12 and lo <= hi)
                if metric in METRICS:
                    bound = 2 if net and column == "contrasts" else 1
                    _need(-bound <= lo <= hi <= bound)
                    common.close(point * queries, round(point * queries))
                    # With 10,000 draws, linear 2.5% and 97.5% quantiles
                    # interpolate adjacent integer counts in fortieths.
                    for endpoint in (lo, hi):
                        scaled = endpoint * queries * 40
                        _need(abs(scaled - round(scaled)) < 1e-8)
                    if not net and column == "arms" and point in (0, 1):
                        _need(lo == point == hi)
    # Common checks cover every within-cell contrast and unsigned level.
    common._group(row, net)
    if not net:
        for arm in ARMS:
            first = _values(row["first"]["arms"][arm])
            exact = _values(row["exact"]["arms"][arm])
            # The same resampled queries supply both flags at every draw.
            _need(all(a <= b for a, b in zip(exact, first, strict=True)))


def _panel(panel, linked=False, net=False):
    _keys(panel, ("overall", "languages", "tasks") if linked else ("overall", "languages"))
    docs, queries, tokens = (32, 512, 1999) if linked else (40, 40, 160)
    _cell(panel["overall"], docs, queries, tokens, net)
    _keys(panel["languages"], LANGUAGES)
    # The fixed development roster has 49 three-ID answers, all arithmetic.
    language_tokens = (994, 1005) if linked else (80, 80)
    for name, length in zip(LANGUAGES, language_tokens, strict=True):
        _cell(panel["languages"][name], docs // 2, queries // 2, length, net)
    common._check_parts(panel["languages"], panel["overall"])
    if linked:
        _keys(panel["tasks"], TASKS)
        for name in TASKS:
            _cell(panel["tasks"][name], 8, 128, 463 if name == "math" else 512, False)
        common._check_parts(panel["tasks"], panel["overall"])


def _net(single):
    for name in ("overall", *LANGUAGES):
        cells = [
            single[tag]["overall"] if name == "overall" else single[tag]["languages"][name]
            for tag in ("intact", "removed", NET)
        ]
        for metric in (*METRICS, "loss"):
            for column in ("arms", "contrasts"):
                for label in cells[0][metric][column]:
                    a, b, diff = (c[metric][column][label] for c in cells)
                    common.close(diff["estimate"], a["estimate"] - b["estimate"])
                    if metric in METRICS and column == "arms":
                        if b["estimate"] == 0:
                            _need(diff == a)
                        if a["estimate"] == 0:
                            for u, v in zip(diff["ci95"], reversed(b["ci95"]), strict=True):
                                common.close(u, -v)


def _hits(row, metric, arm):
    return round(row[metric]["arms"][arm]["estimate"] * row["queries"])


def _transitions(panel, changes):
    _keys(changes, METRICS)
    whole = panel["overall"]
    n = whole["queries"]
    for metric in METRICS:
        _keys(changes[metric], CONTRASTS)
        for name, row in changes[metric].items():
            _keys(row, ("gains", "losses", "ties"))
            _need(all(type(x) is int and x >= 0 for x in row.values()) and sum(row.values()) == n)
            after, before = name.split("_minus_")
            gain, loss = row["gains"], row["losses"]
            _need(gain - loss == _hits(whole, metric, after) - _hits(whole, metric, before))
            for parts in (panel[k] for k in ("languages", "tasks") if k in panel):
                lo = hi = 0
                for cell in parts.values():
                    a, b = (_hits(cell, metric, arm) for arm in (after, before))
                    lo += max(0, a - b)
                    hi += min(a, cell["queries"] - b)
                _need(lo <= gain <= hi)
            # A one-sided change stays one-sided in every resampled subgroup.
            for cell in [whole, *panel["languages"].values(), *panel.get("tasks", {}).values()]:
                m = cell[metric]
                left, right = m["contrasts"][name]["ci95"]
                _need((gain or right <= 0) and (loss or left >= 0))
                if gain == loss == 0:
                    _need(m["arms"][after] == m["arms"][before])

        # On each binary trial, three arms disagree on zero or two edges.
        # Both complete triangles in the five registered pairs obey this.
        for a, b, c in (("two", "one", "project"), ("two", "project", "bypass")):
            distances = [
                n - changes[metric][x + "_minus_" + y]["ties"] for x, y in ((a, b), (a, c), (b, c))
            ]
            _need(2 * max(distances) <= sum(distances) <= 2 * n)

    for name in CONTRASTS:
        after, before = name.split("_minus_")
        common_hits, any_hits = [], []
        for metric in METRICS:
            gains = changes[metric][name]["gains"]
            common_hits.append(_hits(whole, metric, after) - gains)
            any_hits.append(_hits(whole, metric, before) + gains)
        # Both the intersection and union of the two exact hit sets
        # must be contained in their respective first-token hit sets.
        _need(common_hits[1] <= common_hits[0] and any_hits[1] <= any_hits[0])


def _results(doc):
    _keys(doc, ("seed", "draws", "linked", "single", "transitions"))
    _need(type(doc["seed"]) is int and doc["seed"] == 20261230)
    _need(type(doc["draws"]) is int and doc["draws"] == 10000)
    _keys(doc["single"], ("intact", "removed", NET))
    _panel(doc["linked"], linked=True)
    for name, panel in doc["single"].items():
        _panel(panel, net=name == NET)
    _net(doc["single"])
    _keys(doc["transitions"], GROUPS)
    for group, changes in doc["transitions"].items():
        _transitions(doc["linked"] if group == "linked" else doc["single"][group], changes)


def verify(report):
    """Require the registered S30 generation source and a complete packet seal."""
    _keys(report, ("sources", "seals", "results"))
    for field in ("sources", "seals"):
        _keys(report[field], ("generation",))
    source = report["sources"]["generation"]
    seal = report["seals"]["generation"]
    _need(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal))
    _need(
        digest(source) == SOURCE
        and source["part"] == source["kind"] == "generation"
        and source["protocol"] == "flat-ar-depth-development-v1"
        and source["arm"] == "s30-flat-ar-loop-s42"
        and source["arms"] == list(ARMS)
        and source["split"] == "development"
        and source["exploratory"] is True
        and source["eligible_for_nomination"] is source["scheduled_training"] is False
    )
    _results(report["results"])


def _read(path):
    _need(path.is_file() and path.resolve() == path)
    return path.read_bytes()


def _canonical(raw, expected):
    _need(sha256(raw).hexdigest() == expected)
    report = json.loads(raw)
    _need(encode(report) == raw)
    return report


def _matched(a, b, expected):
    raw = _read(a)
    _need(raw == _read(b) and not a.samefile(b))
    return _canonical(raw, expected)


def export(a, b, expected):
    """Read two distinct files and authenticate the identical worker bytes."""
    result = _matched(a, b, expected)
    verify(result)
    return result


def published(expected):
    result = _canonical(_read(PUBLIC), expected)
    verify(result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True, help="independently recorded generation digest")
    parser.add_argument("--pair", nargs=2, type=Path, help="two absolute paths to matched reviews")
    args = parser.parse_args()
    if args.pair:
        sys.stdout.buffer.write(encode(export(*args.pair, args.sha256)))
    else:
        published(args.sha256)
        print("S30 generation verified across 432 estimates and 30 paired transition tables")
