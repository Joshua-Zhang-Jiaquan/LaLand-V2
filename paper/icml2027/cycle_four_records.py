"""Reconcile public cycle-four summaries and rebuild the anonymous appendix insert."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/cycle_four.tex"

SIZE = "shared_text/step-8834.json"
PROFILE = "window_gain/evidence/windows-8954.json"
ORDINARY = "window_gain/evidence/ordinary-10496.json"
COST = "efficiency_v4/steady-10496.json"
SAVES = "restart_audit/checked-10880-10496.json"
REPLAY = "order_65/evidence/both-8954.json"
REVISION = "order_65/evidence/supplement-8954.json"
PACKING = "donor_65/coverage.json"
SOURCES = {
    SIZE: "bb4e3d31d3171dd9be933db13f2591bcdbb461560d5a9410e2c3ac3b826a2edd",
    PROFILE: "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98",
    ORDINARY: "1ffd1e4442b2db296e9d7f59b4c00908db25477183b927330f4c41502e3bc633",
    COST: "ed149b3e71015b4c5fbe91e179ed6d4646e6f33479e7ef3dc9542ae122c0e29f",
    SAVES: "d4323a4b4756c68b01d33de624ac4bd30a754e21fb50fab19b549a6808db5aec",
    REPLAY: "74552bd8fb0c11b6d68a1bf5d0a0e8ff044cc4ed4afc4206b38bda76bedaeeb4",
    REVISION: "738c600c2998893d64eb6ee22c6386f4a35718590fbb39584de7ffce33e4b9d6",
    PACKING: "54704a1a5316e1926acee2998e79fa137b757efe151f732b710dde34f99a27db",
}
ARMS = ("F1", "F2", "H1", "H2")
LANGS = ("chinese", "english")
DOMAINS = (*LANGS, "math", "qa")


def need(ok):
    if not ok:
        raise ValueError("Inconsistent cycle-four development records")


def load():
    data = {}
    for name, digest in SOURCES.items():
        raw = (BASE / name).read_bytes()
        need(sha256(raw).hexdigest() == digest)
        data[name] = json.loads(raw)
    return data


def equal(x, y):
    need(math.isfinite(x) and math.isfinite(y) and abs(x - y) < 1e-11)


def estimate(item, domains=DOMAINS):
    scores = item["by_domain"]
    need(set(scores) == set(domains))
    equal(math.fsum(scores.values()) / len(domains), item["mean"])
    lo, hi = item["ci95"]
    need(-math.inf < lo <= item["mean"] <= hi < math.inf)


def difference(delta, left, right):
    equal(delta["mean"], left["mean"] - right["mean"])
    for d, value in delta["by_domain"].items():
        equal(value, left["by_domain"][d] - right["by_domain"][d])


def positions(step):
    return 4_631_290_880 + (step - 8834) * 1_048_576


def panel(data):
    size, profile, ordinary, cost, saves = (data[k] for k in (SIZE, PROFILE, ORDINARY, COST, SAVES))
    for record, step in ((size, 8834), (profile, 8954), (ordinary, 10496)):
        need(record["split"] == "development" and record["step"] == step)
        need(record["positions"] == positions(step) and set(record["readers"]) == set(ARMS))
    for record in (profile, ordinary):
        need(len({r["checkpoint"] for r in record["readers"].values()}) == 4)
        need(len({r["corpus"] for r in record["readers"].values()}) == 1)

    prev = profile["results"]
    need(saves["profile"] == ordinary["reference"] == SOURCES[PROFILE])
    need(prev["seed"] == profile["seed"] == ordinary["seed"] == cost["seed"] == 42)
    need(ordinary["draws"] == prev["draws"] == 10000)
    need(
        ordinary["training_width"] == profile["cap"] == 65536 and ordinary["scoring_width"] == 16384
    )
    need(cost["cards_per_job"] == 8 and cost["through"] == 10496 and set(cost["arms"]) == set(ARMS))
    need(saves["split"] == "development" and saves["after"] == 9728)
    need(saves["through"] == {"F1": 10880, "F2": 10880, "H1": 10880, "H2": 10496})

    for name, width, n, domains in (
        ("ordinary", 16384, 256, DOMAINS),
        ("constructed", 65536, 40, LANGS),
    ):
        block = prev[name]
        need(block["documents"] == n and block["suffix"] == 256 and block["cap"] == width)
        nll = block["metrics"]["nll"]
        for item in nll.values():
            estimate(item, domains)
        for arm in ARMS:
            difference(nll[arm + "_gain"], nll[arm + "_4k"], nll[arm + "_full"])
        difference(nll["F2_vs_F1_full"], nll["F1_full"], nll["F2_full"])
        difference(nll["F2_vs_F1_gain"], nll["F2_gain"], nll["F1_gain"])
    need(prev["ordinary"]["targets"] != prev["constructed"]["targets"])
    scores = ordinary["contrasts"]
    for item in scores.values():
        estimate(item)
    for family in ("F", "H"):
        a, b = family + "1", family + "2"
        name = b + "_vs_" + a
        difference(scores[name], scores[a + "_16K"], scores[b + "_16K"])
        difference(scores[name + "_context"], scores[b + "_context"], scores[a + "_context"])
    for arm in ARMS:
        change = scores[arm + "_since_profile"]
        difference(change, prev["ordinary"]["metrics"]["nll"][arm + "_full"], scores[arm + "_16K"])
        spec = size["readers"][arm]
        ident = spec["identity"]
        timing = cost["arms"][arm]
        need(spec["text_parameters"] == 200693283 and ident["arm"] == arm and ident["cycle"] == 4)
        need(
            ident["step"] == size["step"]
            and ident["positions"] == size["positions"]
            and ident["seed"] == 42
        )
        need(all(ident[k] == timing[k] for k in ("source", "release")))
        series = saves["readers"][arm]
        need(
            [r["receipt"]["step"] for r in series]
            == list(range(9856, saves["through"][arm] + 1, 128))
        )
        for row in series:
            rec = row["receipt"]
            need(rec["arm"] == arm and rec["positions"] == positions(rec["step"]))
        row = series[5]  # The sixth 128-update interval after step 9,728.
        rec = row["receipt"]
        reader = ordinary["readers"][arm]
        need(
            rec["step"] == timing["last"] == ordinary["step"]
            and row["record"] == reader["evidence"]
        )
        need(rec["sha256"] == reader["checkpoint"] == timing["checkpoint"])
        need(
            timing["through_positions"] == rec["positions"]
            and timing["through_trainer_hours"] == reader["hours"]
        )
        equal(rec["nll"], scores[arm + "_16K"]["mean"])
        equal(row["short"] - rec["nll"], scores[arm + "_context"]["mean"])
        need(
            timing["stage"] == 1
            and timing["last"] - timing["first"] + 1 == timing["updates"] == 128
        )
        need(timing["positions"] == positions(timing["last"]) - positions(timing["first"] - 1))
        need(row["seconds"] > 0 and row["optimizer_hours"] == timing["hours"])
        equal(timing["mean_seconds"] * 128, row["seconds"])
        equal(timing["hours"], row["seconds"] * 8 / 3600)
        equal(timing["positions_per_second"], timing["positions"] / row["seconds"])
    equal(
        cost["credited_hours"],
        math.fsum(v["through_credited_hours"] for v in cost["arms"].values()),
    )

    for key in ("F2_context", "F2_vs_F1", "F2_vs_F1_context"):
        need(saves["pairs"]["10496"][key] == scores[key])
    later = saves["pairs"]["10880"]
    f1, f2 = (saves["readers"][a][-1] for a in ("F1", "F2"))
    for item in later.values():
        estimate(item)
    edge = f1["receipt"]["nll"] - f2["receipt"]["nll"]
    equal(later["F2_vs_F1"]["mean"], edge)
    equal(later["F2_context"]["mean"], f2["short"] - f2["receipt"]["nll"])
    equal(later["F2_vs_F1_context"]["mean"], edge + f2["short"] - f1["short"])
    need(all(scores["F2_16K"]["mean"] < scores[a + "_16K"]["mean"] for a in ARMS if a != "F2"))
    earlier = prev["ordinary"]["metrics"]["nll"]
    need(earlier["H2_full"]["mean"] > earlier["F2_full"]["mean"])
    for item in (scores["F2_vs_F1"], later["F2_vs_F1"]):
        need(item["ci95"][0] > 0)
    for item in (scores["F2_context"], scores["F2_vs_F1_context"], later["F2_vs_F1_context"]):
        need(item["ci95"][0] < 0 < item["ci95"][1])
    need(
        scores["H2_vs_H1"]["ci95"][1] < 0
        and prev["constructed"]["metrics"]["nll"]["F2_gain"]["ci95"][1] < 0
    )


def revisions(data):
    profile, replay, supplement, packing = (data[k] for k in (PROFILE, REPLAY, REVISION, PACKING))
    need(
        packing["panel"] == "constructed"
        and packing["split"] == "development"
        and packing["suffix"] == 256
    )
    need(set(packing["domains"]) == set(LANGS))
    for counts in packing["domains"].values():
        need(counts["rows"] == counts["extends"] + counts["local"] + counts["crossing"] == 20)
        need(counts["complete65"] == 0 and counts["remote_targets"] == counts["extends"] * 256)
    need(sum(v["extends"] for v in packing["domains"].values()) == 2)

    binding, replayed = replay["binding"], replay["results"]
    need(binding["profile"] == SOURCES[PROFILE] and binding["step"] == 8954)
    need(supplement["report"] == SOURCES[REPLAY] and supplement["receipt"] == replay["receipt"])
    need(supplement["draws"] == replayed["draws"] == 10000)
    need(supplement["seed"] == replayed["seed"] == binding["seed"] == 42)
    need(
        replayed["matched_native"] is True
        and replayed["rows"] == 40
        and replayed["conditions"] == 4
    )
    probes = profile["results"]["injected"]
    arms = probes["arms"]
    need(probes["cap"] == 65536 and set(arms) == set(ARMS))
    for arm, by in arms.items():
        overall = by["all"]
        for d in LANGS:
            c = by[d]
            need(c["n"] == c["exact"] == c["unrelated"] == 20 and c["removed"] == 0)
            need(c["latest"] + c["stale"] == 20 and 0 <= c["latest"] <= 20)
        for field in ("n", "exact", "unrelated", "removed", "latest", "stale"):
            need(overall[field] == sum(by[d][field] for d in LANGS))
        if arm in ("F2", "H2"):
            need(profile["readers"][arm]["checkpoint"] == binding["checkpoints"][arm])
            native = replayed["readers"][arm]["counts"]["native"]
            need(
                native
                == {k: overall[k] for k in ("latest", "stale", "exact", "removed", "unrelated")}
            )
    need(arms["F1"]["all"]["latest"] == arms["F2"]["all"]["latest"])
    delta = supplement["h2_minus_f2"]["native"]
    estimate(delta, LANGS)
    for d in LANGS:
        equal(delta["by_domain"][d], (arms["H2"][d]["latest"] - arms["F2"][d]["latest"]) / 20)
    wins, losses, ties = (delta[k] for k in ("increased", "decreased", "tied"))
    need(wins + losses + ties == 40 and delta["ci95"][0] > 0)
    equal(delta["mean"], (wins - losses) / 40)
    need(0 <= arms["H2"]["all"]["latest"] - wins == arms["F2"]["all"]["latest"] - losses <= ties)


def effect(item):
    lo, hi = item["ci95"]
    return rf"\({item['mean']:+.5f}\;[{lo:+.5f},{hi:+.5f}]\)"


def render(data):
    panel(data)
    revisions(data)
    scores = data[ORDINARY]["contrasts"]
    later = data[SAVES]["pairs"]["10880"]
    prior = data[PROFILE]["results"]
    packed = prior["constructed"]["metrics"]["nll"]
    earlier = prior["ordinary"]["metrics"]["nll"]
    counts = {arm: prior["injected"]["arms"][arm]["all"]["latest"] for arm in ARMS}
    revision = data[REVISION]["h2_minus_f2"]["native"]
    lo, hi = revision["ci95"]
    rows = []
    for arm in ARMS:
        loss = scores[arm + "_16K"]["mean"]
        rate = data[COST]["arms"][arm]["positions_per_second"]
        gain = effect(scores[arm + "_context"])
        rows.append(rf"{arm} & {loss:.5f} & {gain} & {rate:,.0f} \\")
    table = "\n".join(rows)
    return rf"""\subsection{{What does a second query change?}}
\label{{app:cycle-four}}
We compared a flat reader (F) and a reader with separate high and
low states (H), each trained with one query (1) or two (2).
The second query uses the first estimate to reread the
same linear state and two retrieved pages. Gates apply the changes in
content and pointer scores without a second search or cell update.
We trained four separate models with 200,693,283 parameters each,
the same data order and one seed.

\begin{{table}}[!ht]
\caption{{Matched step 10,496 at {data[ORDINARY]['positions']:,} training positions per model.
Loss is causal NLL in nats per target. Positive gain favors the longer
input. Rate is training positions per second over the final 128
updates at 65K on eight H100s per model. Saved optimizer updates
through this step total {data[COST]["credited_hours"]:.2f} H100-hours across the four models.}}
\label{{tab:cycle-four}}
\centering
\small
\setlength{{\tabcolsep}}{{6pt}}
\begin{{tabular}}{{lrrr}}
\toprule
Reader & 16K loss & 4K minus 16K loss [95\%] & Rate \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{Ordinary text.}}
For Table~\ref{{tab:cycle-four}} we scored the same final 256 tokens
at both widths on 64 documents each in English, Chinese,
mathematics and QA. At 16K, F1 minus F2 loss was
{effect(scores['F2_vs_F1'])} and H1 minus H2 was
{effect(scores['H2_vs_H1'])}. F2 had the lowest loss.
Its context gain minus F1's was
{effect(scores['F2_vs_F1_context'])}. At step 10,880 the flat
pair gave {effect(later['F2_vs_F1'])} for the loss difference and
{effect(later['F2_vs_F1_context'])} for the gain difference.
Both gain intervals for F2 relative to F1 include zero.

\paragraph{{Packed history and revisions at step 8,954.}}
On 40 packed 65K development rows, F2's 4K minus 65K loss was
{effect(packed['F2_gain'])}. The longer input increased loss.
Only two rows ended in a record extending past the 4K boundary.
On 20 English and 20 Chinese backgrounds we also tested exact
recovery of an inserted four-token value. Each reader succeeded in
all 40 intact cases and all 40 unrelated-key controls. None
recovered a removed value.
After a revision, F1 and F2 each returned the latest value in
{counts['F2']} cases. H1 did so in {counts['H1']} and H2 in {counts['H2']}.
The exploratory H2 minus F2 difference was
\({100*revision['mean']:+.1f}\;[{100*lo:+.1f},{100*hi:+.1f}]\) percentage points.
On ordinary 16K text at this same step, H2 had higher loss
({earlier['H2_full']['mean']:.5f}) than F2 ({earlier['F2_full']['mean']:.5f}).

We reused development panels. The 95\% intervals use 10,000 paired
bootstrap draws of documents or backgrounds within domain or language.
They omit seed variation and multiplicity corrections. F2 and H2
both make two queries, so their revision gap cannot establish the
value of a second query. Inference cost and predictive value beyond
262,144 tokens remain unmeasured here.
"""


def verify():
    need(TEX.read_text(encoding="utf-8") == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()), encoding="utf-8")
    verify()
