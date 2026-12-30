"""Rebuild the additive memory comparison from published development aggregates."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCREENS = ROOT / "results/icml2027/screens"
TEX = HERE / "results/correction.tex"
PAIRED = "paired.json"
ROWS = {
    "08": ("s08-pointer-s42.json", "surviving", "Omit latest first"),
    "18": ("s18-subtraction-s42.json", "subtract", "Subtract all"),
    "19": ("s19-uncorrected-s42.json", "uncorrected", "Keep duplicates"),
    "20": ("s20-resident-s42.json", "evicted", "Resident queue"),
}
SOURCES = {
    "s08-pointer-s42.json": "f036ddf7fa162c9a57b253e18b5cdce2ba04c0dff00e1b12d5806d10d9c6f08a",
    "s18-subtraction-s42.json": "4ec034bbfbd027600701175ca1ce5846db9a83c033f1098c4c44a67b257a676c",
    "s19-uncorrected-s42.json": "d2a3391795b5e4b69a2456ae171ebb40ceb246fab4fe9420a811a0c3f1105da9",
    "s20-resident-s42.json": "865ed87bb6b00435f63592aab292260c743bcc5cdaf7e4c35472c41432c3a8b9",
    # Pin the shared design, four memberships and three complete contrasts only.
    PAIRED: "c4b1ca2aec0ba88cc02446dfaef5db936e680c924cafa6cbe52cd505126c1bab",
}
NEW = set(SOURCES) - {ROWS["08"][0], PAIRED}
DOMAINS = ("english", "chinese", "math", "qa")


def need(condition):
    if not condition:
        raise ValueError("inconsistent additive memory comparison")


def selected(panel, data):
    subset = {k: panel[k] for k in ("split", "step", "positions", "seed", "bootstrap")}
    runs = subset["runs"] = {i: panel["runs"][i] for i in ROWS}
    subset["contrasts"] = {k: panel["contrasts"][k] for k in ("18-08", "19-08", "20-08")}
    raw = json.dumps(subset, sort_keys=True, allow_nan=False).encode()
    need(sha256(raw).hexdigest() == SOURCES[PAIRED])
    design = subset["bootstrap"]
    need(
        subset["split"] == "development"
        and subset["seed"] == 42
        and subset["positions"] == 268435456
        and design["draws"] == 10000
        and design["unit"] == "document"
        and design["language_strata"] == "domain"
    )
    for i, run in runs.items():
        name = ROWS[i][0]
        item = data[name]
        need(
            run["arm"] == item["recipe"]["id"] == name[:-5]
            and run["report"] == SOURCES[name]
            and run["checkpoint"] == item["checkpoint"]
            and run["source"] == item["source"] == runs["08"]["source"]
            and run["step"] == subset["step"] == item["step"] == 512
            and run["data"] == runs["08"]["data"]
            and run["screen"] == run["data"]["screen"]
        )
    return subset["contrasts"]


def load():
    data = {}
    for name, pin in SOURCES.items():
        if name != PAIRED:
            blob = (SCREENS / name).read_bytes()
            need(sha256(blob).hexdigest() == pin)
            data[name] = json.loads(blob)
    data[PAIRED] = selected(json.loads((SCREENS / PAIRED).read_bytes()), data)
    return data


def reach():
    """Recompute the positional restriction from the audited routing and probe code."""
    path = ROOT / "experiments/icml2027/region_bound/certificate.py"
    need(
        sha256(path.read_bytes()).hexdigest()
        == "381040f9d6bfe02c61cad582cb973eb95a7b87e138bf14eec97a54f8a0077fb0"
    )
    bound = runpy.run_path(str(path))["certificate"]()
    queue = bound["screens"]["s20-resident"]
    need(
        bound["span"] == 16384
        and bound["latest_evidence_region"] == 118
        and bound["trials_per_language"] == 20
        and queue["correction"] == "evicted"
        and queue["candidate_pages"] == 15
        and queue["possible_regions"] == [125, 126, 127]
        and queue["region_hits_upper_per_language"] == 0
    )


def endpoint(item, base, i):
    name, mode, _ = ROWS[i]
    recipe = base["recipe"]
    arch = dict(
        adjusted=True,
        copy_dim=64,
        correction=mode,
        decoder="diffusion",
        hierarchy=True,
        memory="additive",
        retrieval="exhaustive",
        size="200m",
        supervision="evidence",
    )
    dev = item["intervals"][-1]["development"]
    linked = dev["linked"]
    overall = linked["overall"]
    need(
        item["recipe"] == dict(recipe, id=name[:-5], architecture=arch)
        and item["params"] == 199690785
        and item["status"] == "complete"
        and item["world"] == dev["world"] == 8
        and item["seed"] == recipe["seed"] == 42
        and item["step"] == item["intervals"][-1]["last"] == 512
        and item["positions"] == 268435456
        and item["split"] == dev["split"] == linked["split"] == "development"
        and dev["panel"] == base["intervals"][-1]["development"]["panel"]
        and dev["protocol"] == "causal-prefix-v1"
        and dev["span"] == 16384
        and dev["retrieve"] is True
        and dev["region_metric"] == ("shortlist_induced_top4" if i == "20" else "coarse_top4")
        and linked["oracle"] is linked["head_off"] is False
        and overall["queries"] == 512
        and overall["learned"]["exact"] == 0
    )
    domains = dev["domains"]
    need(set(domains) == set(DOMAINS))
    for language in DOMAINS[:2]:
        d = domains[language]
        need(d["net"] == d["exact"] == d["removed"] == 0)
        if i == "20":
            need(d["region_hit"] == 0)
    (profile,) = item["profiles"]
    if i in ("08", "18"):
        need(
            profile["replay"]["step"] == 2
            and profile["cost"]["mass_audit"]
            == dict(coordinates=4177920, flagged=0, nonfinite=0, nonpositive=0)
        )
    else:
        need("mass_audit" not in profile["cost"])
    values = {}
    for length in ("long", "short"):
        losses = {k: domains[k][length]["nll"] for k in DOMAINS}
        need(all(math.isfinite(v) and v > 0 for v in losses.values()))
        mean = math.fsum(losses.values()) / len(losses)
        need(mean == dev["metrics"][length]["nll"])
        values[length] = (mean, losses)
    need(values["short"][0] < values["long"][0] == dev["causal"])
    return values


def change(row, trial, base):
    estimate = row["estimate"]
    lo, hi = row["ci95"]
    need(
        all(type(x) in (int, float) and math.isfinite(x) for x in (estimate, lo, hi))
        and lo <= estimate <= hi
        and estimate == trial[0] - base[0]
        and row["domains"] == {k: trial[1][k] - base[1][k] for k in DOMAINS}
    )
    return rf"\({estimate:+.4f}\;[{lo:+.4f},{hi:+.4f}]\)"


def render(data):
    base = data[ROWS["08"][0]]
    scores = {i: endpoint(data[name], base, i) for i, (name, _, _) in ROWS.items()}
    rows = []
    for i, (_, _, label) in ROWS.items():
        cells = [label]
        for length in ("long", "short"):
            score = scores[i][length]
            cells.append(f"{score[0]:.4f}")
            if i == "08":
                cells.append("---")
            else:
                row = data[PAIRED][i + "-08"]["language"][length + "_nll"]
                cells.append(change(row, score, scores["08"][length]))
        rows.append(" & ".join(cells) + r" \\")
    need(
        data[PAIRED]["18-08"]["language"]["long_nll"]["ci95"][0] > 0
        and all(
            data[PAIRED]["19-08"]["language"][length]["ci95"][0] > 0
            and data[PAIRED]["20-08"]["language"][length]["ci95"][1] < 0
            for length in ("long_nll", "short_nll")
        )
    )
    reach()
    lines = "\n".join(rows)
    return rf"""\paragraph{{Correcting duplicate reads.}}
Among the three additive models with the same historical search,
the model that kept exact pages in the background sum and token
count had the highest loss at both lengths (Table~\ref{{tab:correction}}).
The reference omits the latest page before subtracting the selected
older writes. Subtracting all exact pages together gives the same
background in exact arithmetic.
The difference between the trained models cannot establish a
floating-point cause. At update two, each subtraction audit sampled
4,177,920 background mass coordinates. All were finite and positive,
and none triggered a flag. These audits cannot establish stability
later in training or at longer spans.

\begin{{table}}[!ht]
\caption{{Mean causal loss in nats per token on the same final 256
positions across four development domains. Changes compare each row
with the first. Brackets give pointwise 95\% intervals from 10,000
paired document bootstrap draws within domain. The four models
trained for 512 updates on 268,435,456 positions at seed 42.}}
\label{{tab:correction}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Background rule & 16K & Change at 16K & 4K & Change at 4K \\
\midrule
{lines}
\bottomrule
\end{{tabular}}
\end{{table}}

The resident queue accumulates evictions and adds unselected resident
writes. It had the lowest loss at both lengths. Every model had higher
loss at 16K than at 4K. The queue also limits historical search to 15
pages, so this comparison cannot isolate the effect of eviction.
On the 16K single-key probes these pages span regions
125--127, beyond the latest target region (118). This limits routing
credit even if the accumulated state retains the answer. Each model
had zero net exact recoveries on 20 probes per language and solved
none of 512 linked queries.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
