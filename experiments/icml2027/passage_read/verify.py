"""Authenticate prior controls and reconcile aggregate work and gain partitions."""
import argparse
from json import loads
from math import fsum, log
from pathlib import Path

from short_report_262 import count, keys, near, number, require

from . import SCOPES, header, previous, report, wire
from .observe import ARMS


def validate(result):
    keys(result, ("source", "evidence", "comparison"))
    source = result["source"]
    panel = source.get("panel")
    require(type(panel) is str and panel in SCOPES and wire(source) == wire(header(panel)),
            "wrong source")
    earlier = previous(panel)["levels"]
    comp = report.validate(panel, result["comparison"])
    for key in ("safe", "recent", "native"):
        require(wire(comp["levels"][key]) == wire(earlier[key]), "changed comparator")
    for k in ARMS:
        a, b = comp["levels"][k], earlier["exchange_safe" if k == "exchange" else "safe"]
        for name in source["domains"]:
            require(a["by_domain"][name] - b["by_domain"][name] <= log(4.) / 256 + 1.e-9,
                    "excess loss beyond mixture bound")
    e = result["evidence"]
    keys(e, ("work", "maximum", "parts"))
    keys(e["maximum"], ARMS)
    for x in e["maximum"].values():
        require(number(x, 0.) <= 1.e-9, "mixture evidence mismatch")
    w = e["work"]
    keys(w, ("retrieved", "blocks", "atoms", "max_atoms", "peak_rate", "mean_rate",
             "changed", "index_bytes", "outside"))
    total = source["targets"]
    reads = count(w["retrieved"], total)
    blocks = count(w["blocks"], reads * 4)
    changed = count(w["changed"], reads)
    atoms = count(w["atoms"], blocks * 128)
    outside = count(w["outside"], atoms)
    peak = count(w["max_atoms"], 512)
    require(type(w["index_bytes"]) is int
            and w["index_bytes"] == 248070 * 10 + 512 * source["blocks"], "index budget")
    require(reads <= blocks and reads <= atoms and peak <= atoms <= reads * peak
            and (not reads or peak > 0) and changed <= reads, "bad work count")
    r, high = number(w["mean_rate"], 0.), number(w["peak_rate"], 0.)
    require(high <= .125 + 1.e-13 and high <= r * total + 1.e-12
            and r * total <= reads * high + 1.e-9, "invalid mixture weights")
    parts = e["parts"]
    keys(parts, ("present", "absent"))
    for piece in parts.values():
        keys(piece, ("count", "supported", "contribution"))
        size = count(piece["count"], total)
        hits = count(piece["supported"], size)
        gain = number(piece["contribution"])
        require((size or gain == 0.) and (hits or gain <= 1.e-12),
                "impossible gain without new mass")
    require(sum(p["count"] for p in parts.values()) == total
            and sum(p["supported"] for p in parts.values()) <= reads
            and parts["absent"]["supported"] <= outside, "incorrect target coverage")
    require(near(fsum(p["contribution"] for p in parts.values()),
                 comp["effects"]["safe"]["mean"]), "gain contributions do not add up")
    return result


def render(result):
    validate(result)
    panel = result["source"]["panel"]
    e = result["evidence"]
    w = e["work"]
    lines = [report.render(panel, result["comparison"]).rstrip(), "",
             "## Where did the gain over the intact adaptive forecast come from?", "",
             "Present means the observed word had a positive sparse increment in the",
             "adaptive forecast. Supported counts observations assigned positive mass",
             "by the passage histogram. Contributions divide by all targets.", "",
             "| Target group | Positions | Supported | Contribution in nats |",
             "|---|---:|---:|---:|"]
    for group in ("present", "absent"):
        r = e["parts"][group]
        lines.append(f'| {group.title()} | {r["count"]:,} | {r["supported"]:,} | '
                     f'{r["contribution"]:+.8f} |')
    lines += ["", "## Work in the intact reader", "",
              f'The index retained {w["index_bytes"]:,} array bytes per request. '
              f'At {w["retrieved"]:,} positions the reader used at least one block. '
              f'It selected {w["blocks"]:,} blocks and read {w["blocks"] * 128:,} token IDs.',
              f'It offered {w["atoms"]:,} distinct words summed across predictions, '
              f'of which {w["outside"]:,} had no positive adaptive increment. '
              f'The maximum list length was {w["max_atoms"]}.',
              f'The mean passage weight was {w["mean_rate"]:.8f} including empty queries. '
              f'The largest was {w["peak_rate"]:.8f}.',
              f'Rotation changed the histogram at {w["changed"]:,} positions. '
              f'The maximum error relative to the independent evidence check '
              f'was {max(e["maximum"].values()):.3g} nats.', "",
              "Counts exclude the parent, control and verification paths. "
              "No timing inference follows.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("file", type=Path)
    raw = parser.parse_args().file.read_bytes()
    value = loads(raw)
    require(wire(value) == raw, "noncanonical result")
    print(render(value), end="")
