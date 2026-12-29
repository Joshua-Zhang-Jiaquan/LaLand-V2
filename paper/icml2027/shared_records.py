"""Rebuild the shared-page development analysis from pinned aggregate records."""

from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "results/icml2027"
TEX = ROOT / "results/shared_detail.tex"
SOURCES = {
    "screens/shared-generation.json": "c0b200d264ef302eb4fe0ecbd498e6c467655c418eb33d6d13123449dfc1d30c",
    "screens/shared-transitions.json": "2efb59e6e550356f766031cd45ae3c2627ba93147451cde2f7f78de966f90ac4",
    "screens/copy-calibration-generation.json": "307e4f6efbe29cb4f3d78149724856107babc7924cf9eb9dc550f081a6ac43d6",
}
NAMES = ("lexical_neural", "lexical_copy", "protected_neural", "protected_copy")
LABELS = ("Lexical", "Lexical + IDs", "Protected", "Protected + IDs")
TASKS = ("span", "update", "related", "math")
EXPOSURES = ("original", "removed", "latest", "unrelated", "source_shift", "query_earlier")
COEFS = {
    "route_neural": (-1, 0, 1, 0),
    "copy_lexical": (-1, 1, 0, 0),
    "copy_protected": (0, 0, -1, 1),
    "route_copy": (0, -1, 0, 1),
    "protected_copy_minus_lexical_neural": (-1, 0, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(root=INPUTS):
    records = {}
    for k, pin in SOURCES.items():
        raw = (root / k).read_bytes()
        need(sha256(raw).hexdigest() == pin, "changed measurement " + k)
        records[k] = json.loads(raw)
    return records


def close(x, y):
    need(math.isclose(x, y, abs_tol=1e-10, rel_tol=0), "unmatched calculation")


def points(block):
    values = [block["cells"][k]["estimate"] for k in NAMES]
    for k, coeff in COEFS.items():
        close(
            block["contrasts"][k]["estimate"],
            sum(x * c for x, c in zip(values, coeff, strict=True)),
        )
    return values


def interval(obs, scale=1, places=2):
    lo, hi = obs["ci95"]
    need(
        math.isfinite(lo) and math.isfinite(hi) and lo <= hi and math.isfinite(obs["estimate"]),
        "bad paired interval",
    )
    return f"{scale*obs['estimate']:+.{places}f} [{scale*lo:.{places}f}, {scale*hi:.{places}f}]"


def integer(x):
    close(x, round(x))
    return round(x)


def paired(packet, outcomes, calibration):
    need(
        packet["split"] == "development"
        and packet["family"] == "generation"
        and packet["device"] == "cpu"
        and packet["scheduled_training"] is False
        and packet["exploratory"] is True
        and packet["draws"] == 10000
        and packet["bootstrap_seed"] == 20261229
        and packet["cells"] == list(NAMES)
        and packet["coefficients"] == {k: list(v) for k, v in COEFS.items()},
        "study design",
    )
    need(
        outcomes["source"]
        == calibration["paired_sha256"]
        == SOURCES["screens/shared-generation.json"]
        and outcomes["checked_intervals"] == 495
        and outcomes["cells"] == [*NAMES, "separate_copy"]
        and calibration["eligible_for_nomination"] is False,
        "wrong calibration or pairing",
    )
    panel = packet["results"]
    linked = panel["linked"]
    overall = linked["overall"]
    need((overall["documents"], overall["queries"]) == (32, 512), "wrong denominator")
    strata = outcomes["correctness"]
    need(set(strata) == set(TASKS + EXPOSURES), "strata")
    totals = {}
    accepted = total = 0
    for task in TASKS + EXPOSURES:
        size = 128 if task in TASKS else 40
        table = strata[task]
        need(
            sum(table.values()) == size
            and all(
                len(k) == 5 and set(k) <= set("01") and type(n) is int and n > 0 and k[3] == k[4]
                for k, n in table.items()
            ),
            "paired historical outcomes",
        )
        counts = [sum(v for k, v in table.items() if k[i] == "1") for i in range(4)]
        bucket = linked["tasks"][task] if task in TASKS else panel["single"][task]
        exact = points(bucket["metrics"]["exact"])
        need(counts == [integer(x * size) for x in exact], "paired total")
        totals[task] = counts
        gate = calibration["results"]["tasks" if task in TASKS else "conditions"][task]
        need(
            gate["queries"] == size
            and gate["accepted"] == 0
            and gate["calibrated"] == gate["protected"] == counts[2]
            and gate["always"] == counts[3],
            "gate outcomes",
        )
        accepted += gate["accepted"]
        total += size
    exact = overall["metrics"]["exact"]
    nll = points(overall["metrics"]["causal_nll"])
    first = points(overall["metrics"]["first"])
    per_task = [totals[t] for t in TASKS]
    rows = []
    for i, rate in enumerate(points(exact)):
        cols = [x[i] for x in per_task]
        need(sum(cols) == integer(rate * 512), "overall totals")
        row = [LABELS[i], *cols, sum(cols), integer(first[i] * 512), f"{nll[i]:.4f}"]
        rows.append(" & ".join(map(str, row)) + r"\\")
    differences = [a - b - c + d for a, b, c, d in per_task]
    need(
        differences[1] == differences[3] == 0 and all(x == 0 for x in per_task[-1]),
        "task decomposition",
    )
    restored = strata["span"].get("11011", 0)
    gained = strata["related"].get("00011", 0)
    need(differences == [restored, 0, gained, 0], "interaction accounting")
    interaction = exact["contrasts"]["interaction"]
    close(interaction["estimate"] * 512, restored + gained)
    original = totals["original"]
    need(
        original[0] == original[2] and original[1] == original[3] and sum(totals["removed"]) == 0,
        "net evidence result",
    )
    for k in ("native", "protected"):
        work = packet["work"][k]["linked"]
        need(
            work["index_queries"] == work["prepared_blocks"] == 512
            and work["key_pages"] == work["value_pages"] == 1536
            and work["copy_id_pages"] == 1024
            and work["pointer_extra_lookups"] == 0,
            "extra accesses",
        )
    baseline = packet["work"]["native"]["linked"]
    previous = packet["historical"]["linked"]["overall"]["metrics"]
    need(previous["exact"]["estimate"] == 0, "matched binary results")
    return dict(
        BANK_TABLE="\n".join(rows),
        INTERACTION=interval(interaction, 100, 3),
        RESTORED=restored,
        INDIRECT=gained,
        ROUTE_COUNT=512 - packet["historical"]["identical_pairs"]["linked"],
        ACCEPTED=accepted,
        BLOCKS=total,
        RAW=original[0],
        COPIED=original[1],
        NLL_GAP=interval(previous["causal_nll"], 1, 5),
        POSTS=f"{work['bridge_postings']-baseline['bridge_postings']:,}",
        FREQUENCIES=f"{work['frequency_reads']-baseline['frequency_reads']:,}",
        START=integer(baseline["peak_per_row_index_bytes"] / 2**20),
        END=integer(work["peak_per_row_index_bytes"] / 2**20),
    )


def build(records):
    vals = paired(*(records[k] for k in SOURCES))
    source = (ROOT / "shared_template.tex").read_text()
    need(set(re.findall("@([A-Z_]+)@", source)) == set(vals), "missing evidence slot")
    for k, v in vals.items():
        source = source.replace("@" + k + "@", str(v))
    need("@" not in source, "missing value")
    return source


def verify(root=INPUTS):
    text = build(read(root))
    need(TEX.read_text() == text, "shared appendix drift")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(build(read()))
    verify()
    print("Verified four shared reader cells and matched transitions")
