"""Verify the published references, prefix regret, counts and paired quality criteria."""

import argparse
from json import loads
from math import fsum, log
from pathlib import Path

from short_report_262 import count, keys, near, number, require

from . import header, previous, report, wire
from .observe import ARMS, policy


def validate(result):
    keys(result, ("source", "evidence", "comparison"))
    h = result["source"]
    panel = h.get("panel")
    require(wire(header(panel)) == wire(h), "wrong source")
    earlier = previous(panel)
    comp = report.validate(panel, result["comparison"])
    for k in ("read", "flat", "safe", "recent", "native"):
        require(wire(comp["levels"][k]) == wire(earlier["comparison"]["levels"][k]),
                "unmatched control")
    e = result["evidence"]
    keys(e, ("work", "checks", "parts", "index_bytes", "mean_mass", "peak_mass", "efficient"))
    keys(e["work"], ARMS)
    keys(e["checks"], ARMS)
    n = h["targets"]
    base = earlier["evidence"]["work"]
    require(count(e["index_bytes"], 3000000) == base["index_bytes"], "different storage")
    for k, w in e["work"].items():
        keys(w, ("reads", "hits", "votes", "blocks", "atoms", "value_tokens", "stopped"))
        checks = e["checks"][k]
        keys(checks, ("maximum", "peak"))
        p = policy(k)
        bound = log(4. if p == "all" else 2.)
        require(number(checks["peak"], 0.) <= bound + 1e-9
                and number(checks["maximum"], 0.) <= 1e-9, "unverified forecasts")
        reads, halted = count(w["reads"], n), count(w["stopped"], n // 256)
        hit = count(w["hits"], reads)
        blocks = count(w["blocks"], hit * 4)
        votes = count(w["votes"], hit * 512)
        length = count(w["value_tokens"], n * 512)
        atoms = count(w["atoms"], length)
        require(hit <= blocks <= votes and length == blocks * 128 and atoms >= hit,
                "lookup counts inconsistent")
        # Before the first 41 nonempty reads every policy is enabled.
        require(halted <= n - reads <= (256 - 41) * halted, "invalid stop")
        if p == "prefix":
            require(reads == n // 256 * 41, "incorrect fixed schedule")
        if p in ("prior", "all"):
            require(reads == n, "wrong all-read control")
        if p in ("prior", "all", "plain", "prefix", "guard") and k == p:
            require(blocks <= base["blocks"] and hit <= base["retrieved"]
                    and atoms <= base["atoms"], "unmatched intact workload")
            if reads == n:
                require((blocks, hit, atoms) == (base["blocks"], base["retrieved"], base["atoms"]),
                        "changed full lookup")
        if k != "exchange":
            for name in h["domains"]:
                before = comp["levels"]["safe"]["by_domain"][name]
                after = comp["levels"][k]["by_domain"][name]
                require(after - before <= checks["peak"] / 256 + 1e-9, "impossible excess loss")
    guard = e["work"]["guard"]
    enough = 4 * guard["reads"] <= 3 * n and 4 * guard["blocks"] <= 3 * base["blocks"]
    require(e["efficient"] is enough, "wrong work decision")
    high = number(e["peak_mass"], 0.)
    mean = number(e["mean_mass"], 0.)
    require(high <= .125 + 1e-12 and high <= mean * n + 1e-12
            and mean * n <= high * guard["hits"] + 1e-9, "bad mass")
    parts = e["parts"]
    keys(parts, ("absent", "present"))
    for v in parts.values():
        keys(v, ("count", "reads", "contribution"))
        seen = count(v["reads"], count(v["count"], n))
        require(seen or abs(number(v["contribution"])) < 1e-12, "unexplained contribution")
        number(v["contribution"])
    require(sum(v["count"] for v in parts.values()) == n
            and sum(v["reads"] for v in parts.values()) == guard["reads"]
            and near(fsum(v["contribution"] for v in parts.values()),
                     comp["effects"]["safe"]["mean"]), "inconsistent target accounting")
    return result


def render(result):
    validate(result)
    panel = result["source"]["panel"]
    n = result["source"]["targets"]
    e, c = result["evidence"], result["comparison"]
    rows = e["work"]
    good = e["efficient"] and c["decisions"]["advance"]
    decision = "Eligible" if good else "Ineligible"
    w = rows["guard"]
    lines = [report.render(panel, c).rstrip(), "", "## Query count and retained storage", "",
             f"**{decision} for timing.** The primary reader skipped {n-w['reads']:,} of "
             f"{n:,} lookups ({1.-w['reads']/n:.2%}). The work check "
             f"{'passed' if e['efficient'] else 'did not pass'}. It requires reducing both "
             "lookups and value-token reads by at least one quarter.", "",
             f"The opening index required {e['index_bytes']:,} array bytes per history. "
             "Its construction and the earlier adaptive forecast still run. Each control is "
             "charged for its own lookups. Hits count lookups with at least one matching block. "
             "Stopped counts suffixes that ended with at least one skipped lookup.", "",
             "| Arm | Lookups | Hits | Stopped | Posting increments | Blocks | Value tokens | Distinct IDs summed |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ARMS:
        fields = ("reads", "hits", "stopped", "votes", "blocks", "value_tokens", "atoms")
        lines.append("| " + k + " | " + " | ".join(f"{rows[k][a]:,}" for a in fields) + " |")
    lines.extend(["", "## Contribution by target after scoring", "",
                  "Present means the parent offered a positive sparse increment for the "
                  "observed word. Contributions divide by all targets. Skips have zero gain.",
                  "", "| Group | Targets | Lookups | Gain in nats |", "|---|---:|---:|---:|"])
    for name in ("present", "absent"):
        z = e["parts"][name]
        lines.append(f"| {name} | {z['count']:,} | {z['reads']:,} | {z['contribution']:+.8f} |")
    check = e["checks"]["guard"]
    maximum = max(v["maximum"] for v in e["checks"].values())
    lines.extend(["", f"Guard allocated {e['mean_mass']:.6f} mean probability mass to retrieved "
                  f"histograms, including skips, with maximum {e['peak_mass']:.6f}. "
                  f"The worst observed excess loss for any prefix was {check['peak']:.8f} "
                  f"nats against a limit of {log(2.):.8f}. Across all paths the largest "
                  f"discrepancy from independent likelihood products was {maximum:.3g} nats.",
                  "", "Logical work counts cannot establish wall time or GPU cost.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("file", type=Path)
    data = cli.parse_args().file.read_bytes()
    payload = loads(data)
    require(wire(payload) == data, "noncanonical result")
    print(render(payload), end="")
