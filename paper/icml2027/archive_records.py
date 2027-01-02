"""Rebuild the anonymous key-compression appendix from pinned public aggregates."""

from hashlib import sha256
import json
from math import fsum, isfinite

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/archive.tex"
TEMPLATE = ROOT / "archive_template.tex"
RESULT = "archive_report/result.json"
PLAN = "archive_read/DESIGN.md"
PRIOR = "crossed_history/result.json"
PREPLAN = "crossed_history/DESIGN.md"
MISSING = "crossed_history/MISSING.md"
BUDGET = "archive_work/BUDGET.md"
SOURCES = {
    RESULT: "3906f7606e98ec80f2dba7c1fc1a03a975085eddb99b49372cace8196306fbd2",
    PLAN: "1986d4886937aa2bf4b67e097f8a6493b543aab5d9a196e0247eab2c3d238349",
    PRIOR: "253cc5ab67d198fbe9eac939efe1e3d402305d98bcd429822355623fe0930674",
    PREPLAN: "66186926981a28dfa1b659d1ca8ad1d6e5adc971cace7ab60df2897915158706",
    MISSING: "afd066313b6c63733c2e281c46aaa9c5f578b2cc0bec5072cae2008acb63b2c8",
    BUDGET: "735d47270681abacc4c104be2c165de945ad124b522dd98e48c318283a9fe4f7",
}
SHARED = set()
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")
PAIRS = tuple(tuple(pair.split("-")) for pair in (
    "D-RA B-RP V-D W-D B-V B-W Q-D Zero-Global Global-Time Time-Cluster Swap-Cluster "
    "Time-TimeAll Cluster-ClusterAll TimeAll-ClusterAll SwapAll-ClusterAll RL-ClusterAll "
    "ClusterAll-RA ClusterAll-R16 SX-ClusterAll Q-Cluster").split())
ROWS = (16, 17, 7, 20, 13)
N = 64 * 256
LOCAL = 4096
OLD = 16384 - LOCAL


def load():
    records = {}
    for name, pin in SOURCES.items():
        raw = (BASE / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        records[name] = json.loads(raw) if name.endswith(".json") else raw.decode()
    return records


def close(x, y):
    need(type(x) in (int, float) and isfinite(x) and abs(x - y) <= 2e-12)


def count(x, limit):
    need(type(x) is int and 0 <= x <= limit)
    return x


def alignment(d, levels):
    current, prior = d[RESULT], d[PRIOR]
    for name in (PLAN, PREPLAN, MISSING):
        need(sha256(d[name].encode()).hexdigest() == SOURCES[name])
    for record, paths in ((current, (PLAN, PRIOR)), (prior, (PREPLAN, MISSING))):
        need(all(record["protocols"][path] == SOURCES[path] for path in paths))
        need((record["model"], record["step"], record["seed"], record["positions"],
              record["mode"]) == ("F2", 11778, 42, 10_000_000_000, "development"))
    need(current["checkpoint"] == prior["source"]
         and current["panel_digest"] == prior["panel_digest"]
         and current["linked_targets"] == prior["linked_targets"])
    control = current["controls"]
    need(current["measured"] == 64 and current["replayed"] == 64 + len(control["pivots"])
         and control["pivots"] == [0, 15, 16, 31, 32, 123, 255]
         and control["archive_invariant"] is True
         and control["checks"] == control["forecasts"] * 7 == 91)
    need(all(0 <= control[k] <= 2e-5 for k in ("prefix_loss", "prefix_forecast",
                                              "expanded_dot_error")))
    need(prior["controls"]["short_aligned"] is True
         and prior["controls"]["older_positions"] == OLD)
    # Only the preregistered midpoint convention supplies the local reference.
    baseline = prior["outcomes"]["mid"]
    original = {r["path"]: r for r in baseline["losses"]}
    shared = {"N4", "C4_16", "R16", "SX", "RL", "RA", "RP"}
    need(levels.keys() & original.keys() == shared)
    need(all(levels[k] == original[k] for k in shared))
    direct, = [r for r in baseline["effects"] if (r["left"], r["right"]) == ("RL", "RA")]
    close(direct["mean"], levels["RL"]["mean"] - levels["RA"]["mean"])
    return direct


def partition(row, before, after, n, gain):
    need(sum(count(row[k], n // 256) for k in ("wins", "ties", "losses")) == n // 256)
    old = before - count(row["broken"], n)
    need(0 <= old == after - count(row["fixed"], n) <= n - row["broken"] - row["fixed"])
    groups = row["groups"]
    need(set(groups) == set(GROUPS))
    need(sum(count(g["targets"], n) for g in groups.values()) == n)
    for k in ("fixed", "broken"):
        need(sum(count(g[k], g["targets"]) for g in groups.values()) == row[k])
    for g in groups.values():
        m = g["targets"]
        need(g["fixed"] + g["broken"] <= m and (g["gain"] is None) == (m == 0))
        close(g["contribution"], g["gain"] * m / n if m else 0.)
    close(fsum(g["contribution"] for g in groups.values()), gain)


def paired(record, levels):
    """Reconcile all 20 comparisons using the released joint bootstrap critical value."""
    c, check = record["comparison"], record["independent"]
    need((c["documents"], c["targets"], c["draws"], c["seed"]) == (64, N, 20000, 177313))
    need(not c["interactions"] and len(c["effects"]) == check["effects"] == 20
         and check["constant"] == 0 and 0 <= check["maximum"] <= 1e-12)
    close(c["critical"], check["critical"])
    need(c["critical"] > 0)
    for x in levels.values():
        need(set(x["domains"]) == set(x["by_domain"]) == set(DOMAINS)
             and min(x["domains"].values()) >= 0)
        close(x["mean"], fsum(x["domains"].values()) / 4)
        need(count(x["correct"], N) == sum(count(k, N // 4) for k in x["by_domain"].values()))
    rows = {}
    for i, (a, b) in enumerate(PAIRS, 1):
        e = rows[i] = c["effects"][i - 1]
        need((e["left"], e["right"]) == (a, b) and e["descriptive"] is False and e["sd"] > 0)
        need(set(e["domains"]) == set(e["by_domain"]) == set(DOMAINS))
        first, last = levels[a], levels[b]
        close(e["mean"], first["mean"] - last["mean"])
        close(e["mean"], fsum(e["domains"].values()) / 4)
        radius = c["critical"] * e["sd"]
        lo, hi = e["simultaneous"]
        close(lo, e["mean"] - radius)
        close(hi, e["mean"] + radius)
        partition(e, first["correct"], last["correct"], N, e["mean"])
        parts = e["by_domain"].values()
        for domain in DOMAINS:
            close(e["domains"][domain], first["domains"][domain] - last["domains"][domain])
            partition(e["by_domain"][domain], first["by_domain"][domain],
                      last["by_domain"][domain], N // 4, e["domains"][domain])
        for k in ("wins", "ties", "losses", "fixed", "broken"):
            need(e[k] == sum(p[k] for p in parts))
        for name, group in e["groups"].items():
            need(group["targets"] == rows[1]["groups"][name]["targets"])
            cells = [p["groups"][name] for p in parts]
            for k in ("targets", "fixed", "broken"):
                need(group[k] == sum(cell[k] for cell in cells))
            close(group["contribution"], fsum(cell["contribution"] for cell in cells) / 4)
    return rows


def costs(d):
    """Recompute storage and two dense similarity products for the 16K geometry only."""
    vectors = OLD // 128 * 4
    key = 640 * 2
    selectors = OLD * 2 // 8
    packed, original = vectors * key + selectors + OLD, OLD * key
    common = LOCAL * key + (LOCAL + OLD) * 4
    need(vectors == 384 and selectors == 3072 and packed == d[RESULT]["archive_bytes"]["cluster"])
    table = d[BUDGET].split("## Reference geometry at 16,384 positions\n")[1].split("\n## ")[0]
    for label, older, size in (("RA", OLD, original), ("TimeAll / ClusterAll", vectors, packed)):
        grouped = label != "RA"
        need(f"| {label} | {older:,} | {older * key:,} | {selectors if grouped else 0:,} | "
             f"{OLD if grouped else 0:,} | {size:,} | {size / original:.6f} | {size + common:,} | "
             f"{(size + common) / (original + common):.6f} |" in table)
        address, opportunity = (LOCAL + older) * 258, (LOCAL + older) * 256
        ratio = (address + opportunity) / ((LOCAL + OLD) * (258 + 256))
        need(f"| {label} | {address:,} | {640 * address:,} | {opportunity:,} | "
             f"{640 * opportunity:,} | {640 * (address + opportunity):,} | {ratio:.6f} |" in table)
    need(f"| RA / TimeAll / ClusterAll | {258 * (LOCAL + OLD):,} |" in table)
    return dict(SMALL=f"{packed // 1024}", ORIGINAL=f"{original // 2**20}",
                KEPT=f"{packed + common:,}", FULL=f"{original + common:,}",
                PRODUCTS=f"{100 * (vectors + LOCAL) / (LOCAL + OLD):.2f}")


def validate(d):
    record = d[RESULT]
    levels = {r["path"]: r for r in record["comparison"]["losses"]}
    need(len(levels) == len(record["comparison"]["losses"]) == 20)
    original = alignment(d, levels)
    rows = paired(record, levels)

    def benefit(i, margin):
        return rows[i]["mean"] >= margin and rows[i]["simultaneous"][0] > 0

    checks = dict(improves=benefit(16, .01), retains=rows[17]["simultaneous"][1] < .02,
                  organization=benefit(14, .002) and benefit(15, .002),
                  opportunity=benefit(13, .002), scalar_cost=rows[7]["simultaneous"][1] < .002)
    need(checks == dict(improves=True, retains=False, organization=True,
                        opportunity=False, scalar_cost=True))
    reported = record["comparison"]["checks"]
    need(set(reported) == set(checks) and all(reported[k] is v for k, v in checks.items()))
    need(rows[17]["simultaneous"][0] > .02 and rows[20]["simultaneous"][1] < 0)
    for i in (7, 13):
        lo, hi = rows[i]["simultaneous"]
        need(lo < 0 < hi)
    close(rows[16]["mean"] + rows[17]["mean"], original["mean"])
    close(rows[17]["mean"], rows[1]["mean"] + rows[7]["mean"]
          - rows[20]["mean"] - rows[13]["mean"])
    # RL to RA via ClusterAll must give the same occurrence contributions as
    # the earlier release. The interval families remain separate.
    need(set(original["groups"]) == set(GROUPS))
    for name, base in original["groups"].items():
        x, y = rows[16]["groups"][name], rows[17]["groups"][name]
        need(base["targets"] == x["targets"] == y["targets"])
        close(base["contribution"], x["contribution"] + y["contribution"])
        need(base["fixed"] - base["broken"] == x["fixed"] + y["fixed"] - x["broken"] - y["broken"])
    need(rows[16]["groups"]["far"]["contribution"] > rows[16]["mean"] > 0)
    return levels, rows, original["mean"], costs(d)


def render(d):
    levels, rows, direct, values = validate(d)
    table = []
    for i in ROWS:
        e = rows[i]
        a, b = e["left"], e["right"]
        lo, hi = e["simultaneous"]
        change = levels[b]["correct"] - levels[a]["correct"]
        table.append(rf"{a} \(-\) {b} & {levels[a]['mean']:.6f} & {levels[b]['mean']:.6f} & "
                     rf"\({e['mean']:+.6f}\) & \([{lo:+.6f},{hi:+.6f}]\) & \({change:+d}\) \\")
    groups = rows[16]["groups"]
    rest = fsum(v["contribution"] for k, v in groups.items() if k != "far")
    values.update(ROWS="\n".join(table), SAVING=f"{direct:.6f}",
                  SHARE=f"{100 * rows[16]['mean'] / direct:.2f}",
                  LOW=f"{rows[17]['simultaneous'][0]:.6f}",
                  HIGH=f"{rows[7]['simultaneous'][1]:.6f}",
                  COST=f"{-rows[20]['mean']:.6f}", FAR=f"{groups['far']['targets']:,}",
                  PART=f"{groups['far']['contribution']:+.6f}", REST=f"{rest:+.6f}")
    text = TEMPLATE.read_text()
    for key, value in values.items():
        marker = "@" + key + "@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
