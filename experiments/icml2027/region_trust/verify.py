"""Check source, totals and overlap with the two earlier populations."""
import argparse
from json import loads
from math import fsum
from pathlib import Path

from short_report_262 import count, keys, number, require

from . import MODES, SCOPES, TOL, VIEWS, header, previous, wire
from . import report


def validate(result):
    keys(result, ("source", "evidence", "comparison"))
    panel = result["source"].get("panel")
    require(panel in SCOPES and wire(result["source"]) == wire(header(panel)), "wrong evidence")
    old = previous(panel)
    comparison = result["comparison"]
    report.validate(panel, comparison)
    for name in ("pooled", "keep", "return", "half", "safe", "recent", "native", "exchange_pooled"):
        require(wire(comparison["levels"][name]) == wire(old["levels"][name]),
                "previous score changed")
    keys(result["evidence"], VIEWS)
    cap = result["source"]["groups"]
    for view, proof in result["evidence"].items():
        gates = old["views"][view]["gates"].values()
        positions = sum(x["eligible"] for x in gates)
        votes = sum(x["votes"] for x in gates)
        keys(proof, ("work", "maximum"))
        keys(proof["maximum"], ("rate", "native", "sparse", "loss", "posterior", "pooled"))
        for value in proof["maximum"].values():
            require(number(value, 0.) <= TOL, "reconstruction error")
        keys(proof["work"], MODES)
        for name, item in proof["work"].items():
            keys(item, ("positions", "multiple", "revisits", "updates", "votes", "mean_retain"))
            require(count(item["positions"], positions) == positions and count(item["votes"], votes)
                    == votes, "posting coverage changed")
            multiple = count(item["multiple"], positions)
            count(item["revisits"], positions)
            bound = 1 if name == "pool" else cap
            updates = count(item["updates"], min(votes, positions * bound))
            require(positions + multiple <= updates <= positions + (bound - 1) * multiple,
                    "group totals outside limits")
            if not updates:
                require(item["mean_retain"] is None, "inactive rate")
            else:
                require(number(item["mean_retain"], 0.) <= 1., "rate outside unit interval")
                if name == "pool":
                    earlier = fsum(x["eligible"] * (x["mean_retain"]["pooled"] or 0.)
                                   for x in gates) / positions
                    require(abs(earlier - item["mean_retain"]) <= TOL, "changed pooled weight")
    return result


def render(result):
    validate(result)
    panel = result["source"]["panel"]
    body = report.render(panel, result["comparison"])
    lines = [body.rstrip(), "", "## Reading and update counts", "",
             "Multiple counts positions with two or more active groups. Revisit counts positions",
             "with at least one previously active group. Mean trust averages over group updates.",
             "All measurements include the same 256 predictions per recipient.", "",
             "| View | Rule | Positions | Multiple | Revisit | Votes | Updates | Mean trust |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for view in VIEWS:
        for name in MODES:
            q = result["evidence"][view]["work"][name]
            rate = "—" if not q["updates"] else f'{q["mean_retain"]:.6f}'
            lines.append(f'| {view} | {name} | {q["positions"]:,} | {q["multiple"]:,} | '
                         f'{q["revisits"]:,} | {q["votes"]:,} | {q["updates"]:,} | {rate} |')
    lines += ["", "These counts describe selected evidence. They do not measure elapsed time.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("file", type=Path)
    raw = parser.parse_args().file.read_bytes()
    value = loads(raw)
    require(wire(value) == raw, "noncanonical result")
    print(render(value), end="")
