"""Rebuild the two memory contrasts and the lexical versus recent comparison."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCREENS = REPO / "results/icml2027/screens"
TEX = HERE / "results/gates.tex"
GATES = "memory-gates.json"
PAIRED = "paired.json"
RECENT = "s15-recent-s42.json"
LEXICAL = "s17-lexical-s42.json"
SOURCES = {
    GATES: "979dd8d6dded7f5fe8ce2f07ef6a3a1ea0410a809b99ba5c2b69339eaa43449c",
    "s08-pointer-s42.json": "f036ddf7fa162c9a57b253e18b5cdce2ba04c0dff00e1b12d5806d10d9c6f08a",
    "s09-forget-s42.json": "0a63450f9f60248c8f0a21e5d648513fd2098502c36f394e43af73f48bed4358",
    "s10-write-s42.json": "b0e69e8fc207add6ba031538006759dfcdabc532836052a80760859c663a9251",
    "s11-gated-s42.json": "187ab7358c290d68d9f710f5b0ccea8ed1a6539a711c344f06df9dfc937df143",
    "s12-add-unadjusted-s42.json": "dc0ee0cfb26ebc18a26d884114100f3b042706d855c15bccd6b89b22730a2aec",
    "s13-gated-unadjusted-s42.json": "b4016f95422d13a02afe9d33d45788a178ebbf33bb7780b2cd681a2d36eefb2b",
    RECENT: "55c9170d28c4308e089b973758d21503399c26f2feff07012cb7cd69572bf51c",
    LEXICAL: "47abf0adbe3e8f09c32605c2e57e11a2bc843d2150b3bb2882118d9495a31f85",
    # Only the 17-15 entry is fixed in this growing panel.
    PAIRED: "e121e287f788ac521f02d46e5e2e75a89e1682c257fe02564838abd362bd1076",
}
# The paired runs bind the same three training shards and screen.
DATA = "b4dc5931ce45f8ca5d515d0ba9dd7930942b1cc81124d5c80b0d8906eece08a4"
NEW = set(SOURCES) - {"s08-pointer-s42.json", LEXICAL, PAIRED}
ADJUSTMENT_ROWS = (
    ("Remove adjustment, additive", "S12-S08"),
    ("Remove adjustment, both gates", "S13-S11"),
    ("Second change minus first", "interaction"),
    ("Add both gates, adjusted", "S11-S08"),
    ("Add both gates, unadjusted", "S13-S12"),
)


def need(ok):
    if not ok:
        raise ValueError("inconsistent memory or retrieval comparison")


def selected(panel, data):
    need(
        panel["split"] == "development"
        and panel["seed"] == 42
        and panel["step"] == 512
        and panel["positions"] == 268435456
        and panel["bootstrap"]
        == dict(
            draws=10000,
            language_seed=77,
            language_strata="domain",
            linked_and_probe_seed=42,
            linked_strata="domain and task",
            single_key_strata="language",
            unit="document",
        )
    )
    recent, lexical = (panel["runs"][slot] for slot in ("15", "17"))
    need(all(recent[key] == lexical[key] for key in ("data", "source", "screen")))
    need(sha256(json.dumps(recent["data"], sort_keys=True).encode()).hexdigest() == DATA)
    for run, name in ((recent, RECENT), (lexical, LEXICAL)):
        item = data[name]
        need(
            run["arm"] == item["recipe"]["id"] == name[:-5]
            and run["report"] == SOURCES[name]
            and run["checkpoint"] == item["checkpoint"]
            and run["source"] == item["source"]
            and run["screen"] == run["data"]["screen"]
            and run["step"] == item["step"] == 512
        )
    blob = json.dumps(panel["contrasts"]["17-15"], sort_keys=True, allow_nan=False).encode()
    need(sha256(blob).hexdigest() == SOURCES[PAIRED])
    return json.loads(blob)


def load():
    data = {}
    for name, pin in SOURCES.items():
        if name != PAIRED:
            raw = (SCREENS / name).read_bytes()
            need(sha256(raw).hexdigest() == pin)
            data[name] = json.loads(raw)
    data[PAIRED] = selected(json.loads((SCREENS / PAIRED).read_bytes()), data)
    return data


def memory(data):
    sys.path.insert(0, str(REPO / "experiments/icml2027"))
    try:
        from gate_panel import LABELS, verify

        need(verify.verify(data[GATES], SCREENS) == dict(screens=6, point_estimates=84))
        for slot, label in LABELS.items():
            item = data[f"s{label}-s42.json"]
            values = verify.endpoint(item, slot)
            need(
                item["checkpoint"] == data[GATES]["members"][slot]["checkpoint"]
                and item["world"] == 8
                and item["recipe"]["architecture"]["supervision"] == "evidence"
                and values["exact"] == 0
            )
    finally:
        sys.path.pop(0)
    return data[GATES]["effects"]


def point(row, expected=None, scale=1, digits=4):
    value = row["estimate"]
    a, b = row["ci95"]
    need(
        all(type(n) in (float, int) and math.isfinite(n) for n in (value, a, b))
        and a <= value <= b
        and (expected is None or math.isclose(value, expected, abs_tol=1e-9, rel_tol=0))
    )
    return rf"\({value*scale:+.{digits}f}\;[{a*scale:+.{digits}f},{b*scale:+.{digits}f}]\)"


def retrieval(data):
    a, b = data[RECENT], data[LEXICAL]
    cfg = a["recipe"]
    arch = cfg["architecture"]
    need(
        arch["retrieval"] == "recent"
        and arch["memory"] == "additive"
        and arch["supervision"] == "none"
        and cfg["router_weight"] == 0
        and arch["adjusted"] is True
        and arch["copy_dim"] == 64
        and dict(cfg, id=LEXICAL[:-5], architecture=dict(arch, retrieval="lexical")) == b["recipe"]
        and a["params"] == b["params"] == 199690785
    )
    for item in (a, b):
        dev = item["intervals"][-1]["development"]
        linked = dev["linked"]
        scores = linked["overall"]
        need(
            item["status"] == "complete"
            and item["step"] == item["intervals"][-1]["last"] == 512
            and item["world"] == 8
            and item["seed"] == 42
            and item["positions"] == 268435456
            and item["split"] == dev["split"] == linked["split"] == "development"
            and dev["span"] == 16384
            and dev["retrieve"] is True
            and linked["oracle"] is linked["head_off"] is False
            and (scores["documents"], scores["queries"], scores["tokens"]) == (32, 512, 1999)
        )
    x, y = (v["intervals"][-1]["development"] for v in (a, b))
    u, v = (d["linked"]["overall"]["learned"] for d in (x, y))
    lang, link = (data[PAIRED][k] for k in ("language", "linked"))
    need(
        x["causal"] < y["causal"]
        and u["causal_nll"] > v["causal_nll"]
        and u["exact"] == 0
        and v["exact"] * 512 == 235
        and link["learned_causal_nll"]["unit"] == "tokens"
        and link["learned_exact"]["unit"] == "answers"
    )
    benefit = lang["change_in_context_benefit"]
    need(benefit["ci95"][0] < 0 < benefit["ci95"][1])
    difference = y["metrics"]["short"]["nll"] - x["metrics"]["short"]["nll"]
    return (
        point(lang["long_nll"], y["causal"] - x["causal"]),
        point(link["learned_causal_nll"], v["causal_nll"] - u["causal_nll"]),
        point(link["learned_exact"], v["exact"] - u["exact"], 100, 2),
        point(benefit, difference - (y["causal"] - x["causal"])),
    )


def render(data):
    effects = memory(data)
    design = effects["memory_adjustment"]
    post = effects["forget_write"]
    language, linked, exact, context = retrieval(data)
    text = design["long_nll"]
    change = design["context_benefit"]["interaction"]
    need(
        text["S12-S08"]["ci95"][0] > 0
        and text["S13-S11"]["ci95"][0] < 0 < text["S13-S11"]["ci95"][1]
        and text["interaction"]["ci95"][1] < 0
        and change["ci95"][0] < 0 < change["ci95"][1]
    )

    def row(label, design, key):
        x, y = (point(design[m][key]) for m in ("long_nll", "linked_nll"))
        return rf"{label} & {x} & {y} \\"

    rows = [row(label, design, key) for label, key in ADJUSTMENT_ROWS]
    rows.append(row(r"Forget $\times$ write, adjusted", post, "interaction"))
    rows.append(rf"Lexical minus recent & {language} & {linked} \\")
    lines = "\n".join(rows)
    return rf"""\paragraph{{Learned gates and count adjustment.}}
For \(n_e\) exact and \(n_b\) background positions, count adjustment
scales the background mass by
\(\min(1,n_e/\max(1,n_b))\). The forget and write gates weight the
previous state and new contributions, respectively.
Removing the count adjustment increased 16K text loss most for
additive memory. With both gates enabled, the interval for this
change included zero. Our training plan specified the difference
between these changes. We also examined the forget and write gates
separately after seeing the results. Their interaction measures
the effect of enabling write gating with forgetting minus the
effect without forgetting, holding adjustment fixed.

\begin{{table}}[!ht]
\caption{{Changes in causal loss in nats per token. Lower is better.
All models trained for 512 updates at seed 42 (268,435,456 positions).
Brackets give pointwise 95\% intervals from 10,000 paired document
bootstrap draws within strata. The last row compares retrieval rules
in a separate pair of runs.}}
\label{{tab:gates}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrr}}
\toprule
Change & 16K text & Linked answers \\
\midrule
{lines}
\bottomrule
\end{{tabular}}
\end{{table}}

The first six rows of Table~\ref{{tab:gates}} use exhaustive search
with evidence supervision and correct the linear state for surviving
writes. None of these six models recovered a complete linked answer
in 512 queries. For the change in 4K minus 16K loss, the planned
interaction was {point(change)} nats per token. The interval spans
zero, leaving the contribution of additional context unresolved.

\paragraph{{Lexical and recent retrieval.}}
The lexical reader with a pointer from Table~\ref{{tab:screen}} selects
two older pages alongside the latest page. Its control uses the three
most recent pages. Both use adjusted additive memory and no router
supervision. The lexical model recovered 235 of 512 linked answers and
the recent model recovered none, a change of {exact} percentage points.
The lexical model had higher 16K text loss. Its change in 4K minus 16K
loss relative to the control was {context} nats per token.
The intervals describe document variation at one training seed.
The runs match on exposure and can differ in compute.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
