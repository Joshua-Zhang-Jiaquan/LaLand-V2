"""Render the pilot endpoint and routing-screen insert from verified aggregate bytes only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "results"
BASE = HERE.parents[1] / "results" / "icml2027"
ARMS = {"07": "evidence", "08": "pointer", "14": "index", "17": "lexical"}
TASKS = ("span", "update", "math", "related")
PINNED = {
    "phase-a/endpoint-8834.json",
    "phase-a/score-pilot-16k.json",
    "objective/objectives.json",
    "objective/score-objectives.json",
    "screens/anchor.json",
    "screens/route-posthoc.json",
    "screens/conditional-coverage.json",
    "screens/conditional-cpu.json",
    "screens/conditional-h100.json",
    "screens/content-posthoc.json",
    *(f"screens/s{slot}-{label}-s42.json" for slot, label in ARMS.items()),
}


def check(valid, what):
    if not valid:
        raise ValueError(what)


def load(base=BASE):
    items = {}
    for line in (ART / "routing.sha256").read_text().splitlines():
        sha, name = line.split()
        check(name in PINNED and name not in items, "unexpected routing record")
        raw = (base / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == sha, "aggregate changed")
        items[name] = json.loads(raw)
    check(set(items) == PINNED, "missing routing records")
    end = items["phase-a/endpoint-8834.json"]
    serial = items["phase-a/score-pilot-16k.json"]
    (final,) = serial["measurements"]
    check(
        end["step"] == 8834
        and end["positions"] == 4631290880
        and end["gate"]["state"] == "held at development gate"
        and end["checkpoint"] == final["checkpoint"]["sha256"],
        "pilot identity",
    )
    sel = items["objective/objectives.json"]
    causal = items["objective/score-objectives.json"]
    knob = sel["objective"]
    check(
        knob == "a1r1-w5"
        and len(causal["measurements"]) == 6
        and set(sel["checkpoints"].values())
        == {q["checkpoint"]["sha256"] for q in causal["measurements"]},
        "objectives",
    )
    check(
        all(
            q["linked"]["overall"][cond]["exact"] == 0
            for q in causal["measurements"]
            for cond in ("learned", "oracle")
        ),
        "unexpected answer",
    )
    anchor = items["screens/anchor.json"]
    check(
        anchor["anchor"] == "17-lexical"
        and not any(q["gate_counts"] for q in anchor["rows"].values()),
        "screen identity",
    )
    runs = {}
    for k, label in ARMS.items():
        key = k + "-" + label
        row = items["screens/s" + key + "-s42.json"]
        dev = row["intervals"][-1]["development"]
        check(
            row["step"] == 512
            and row["positions"] == 268435456
            and row["seed"] == 42
            and row["status"] == "complete"
            and row["world"] == 8
            and row["split"] == "development"
            and row["recipe"]["answer_weight"] == 0.05
            and dev["linked"]["overall"]["queries"] == 512
            and not dev["linked"]["oracle"]
            and dev["retrieve"]
            and dev["decoder"] == "diffusion"
            and row["params"] == (199635840 if k == "07" else 199690785),
            "different arms",
        )
        if k != "07":
            check(anchor["rows"][key]["checkpoint"] == row["checkpoint"], "anchor mismatch")
        runs[k] = row
    check(
        len({r["source"] for r in runs.values()}) == 1
        and len({r["checkpoint"] for r in runs.values()}) == 4,
        "source",
    )
    docs = [r["intervals"][-1]["development"] for r in runs.values()]
    check(
        all(
            d["panel"] == docs[0]["panel"]
            and d["linked"]["bindings"] == docs[0]["linked"]["bindings"]
            for d in docs
        ),
        "different panels",
    )
    return serial, causal, runs


def intervention_tokens(runs, base=BASE):
    """Reconcile the post hoc prefix intervention with the fixed 512-step selection."""
    post = json.loads((base / "screens/route-posthoc.json").read_text())
    coverage = json.loads((base / "screens/conditional-coverage.json").read_text())
    check(post["exploratory"] and post["draws"] == 10000, "wrong route protocol")
    check(post["split"] == coverage["split"] == "development", "wrong split")
    for slot, label in (("08", "exhaustive"), ("14", "indexed"), ("17", "lexical")):
        run = runs[slot]
        rec = post["records"][label]
        dev = run["intervals"][-1]["development"]["linked"]
        linked = rec["linked"]
        check(
            rec["checkpoint"]["sha256"] == run["checkpoint"]
            and rec["world"] == 8
            and linked["bindings"] == dev["bindings"]
            and linked["overall"]["queries"] == 512
            and linked["overall"]["complete_hits"] == dev["overall"]["complete_hits"]
            and linked["overall"]["learned"]["exact"] == dev["overall"]["learned"]["exact"]
            and linked["oracle"] and linked["head_off"],
            "unmatched route intervention",
        )
    check(
        coverage["checkpoint"] == runs["17"]["checkpoint"]
        and coverage["exploratory"]
        and not coverage["generation"]
        and coverage["bindings"] == linked["bindings"],
        "unmatched prefix intervention",
    )
    rows = []
    for key, name in (
        ("learned", "Live"),
        ("oracle", "Forced evidence"),
        ("wrong", "Wrong pages"),
        ("learned_head_off", "Live, copy disabled"),
    ):
        part = linked["overall"][key]
        rows.append(
            f"{name} & {part['causal_nll']:.3f} & {512*part['first']:.0f} & {512*part['exact']:.0f} "
            + r"\\"
        )
    pos = rec["posthoc"]["overall"]
    pre, shifted = pos["original"], pos["shifted"]
    stats = coverage["linked"]["overall"]
    effects = linked["paired"]
    check(
        pre["reply_first"] == shifted["reply_first"] == pos["documents"] == 40
        and stats["lexical"] == linked["overall"]["complete_hits"]
        and stats["gains"] == stats["protected"] - stats["lexical"]
        and stats["losses"] == 0
        and coverage["linked"]["tasks"]["related"]["gains"] == stats["gains"]
        and linked["tasks"]["math"]["oracle"]["exact"] == 0
        and linked["tasks"]["related"]["oracle"]["exact"] == 0,
        "interpretation requires revision",
    )

    cpu = json.loads((base / "screens/conditional-cpu.json").read_bytes())
    on_cpu = cpu["results"]["linked"]
    before = on_cpu["overall"]["counts"]
    content = json.loads((base / "screens/content-posthoc.json").read_bytes())
    h100 = content["anchors"]["s17-lexical-s42"]
    bindings = h100["results"]["bindings"]["overall"]
    q = h100["results"]["linked"]
    comparison = q["overall"]["all"]
    update = q["tasks"]["update"]["all"]
    native = runs["17"]["checkpoint"]
    check(cpu["metadata"]["device"] == "CPU" and cpu["metadata"]["precision"] == "bf16"
          and cpu["metadata"]["checkpoint"] == h100["checkpoint"]["sha256"] == native
          and cpu["metadata"]["split"] == content["split"] == "development"
          and content["exploratory"] and h100["results"]["draws"] == 10000
          and q["bindings"] == linked["bindings"], "unmatched reader intervention")
    check(before["lexical"]["complete_hits"] == stats["lexical"]
          and before["protected"]["complete_hits"] == stats["protected"]
          and before["complete_gains"] == stats["gains"]
          and before["exact_gains"] == 0
          and before["exact_losses"] == on_cpu["tasks"]["span"]["counts"]["exact_losses"]
          == before["lexical"]["exact"] - before["protected"]["exact"] > 0,
          "review CPU comparison")
    check(bindings["original"]["queries"] == bindings["query_earlier"]["queries"] == 40
          and bindings["query_earlier"]["reply_first"] == 40
          and bindings["query_earlier"]["frozen"]["exact"] == 0
          and comparison["learned"]["exact"] == 512 * linked["overall"]["learned"]["exact"]
          and comparison["learned"]["exact"] - comparison["frozen"]["exact"]
          == update["learned"]["exact"] - update["frozen"]["exact"] > 0
          and q["overall"]["first_query"]["queries"] == 32, "review H100 replacement")

    replay = json.loads((base / "screens/conditional-h100.json").read_bytes())
    worker = replay["worker"]
    gpu = replay["results"]["linked"]
    total = gpu["overall"]["counts"]
    delta = gpu["overall"]["protected_minus_lexical"]
    check(
        replay["exploratory"] and replay["split"] == "development"
        and replay["protocol"] == "icml2027-s17-protected-pair-v1"
        and replay["checkpoint"]["sha256"] == native
        and worker["world"] == 8 and worker["device"] == "H100"
        and worker["precision"] == "bf16"
        and cpu["results"]["paired_inputs"] == replay["results"]["paired_inputs"]
        and total["queries"] == 512 and total["tokens"] == 1999,
        "unmatched protected search replay",
    )
    for task in ("overall", *TASKS):
        actual = (gpu["overall"] if task == "overall" else gpu["tasks"][task])["counts"]
        reference = linked["overall"] if task == "overall" else linked["tasks"][task]
        direct = reference["learned"]
        check(
            actual["queries"] == reference["queries"]
            and actual["lexical"]["complete_hits"] == reference["complete_hits"]
            and actual["lexical"]["causal_nll"] == direct["causal_nll"]
            and all(actual["lexical"][k] == direct[k] * actual["queries"]
                    for k in ("first", "exact")),
            "protected search changed the original H100 reference",
        )
    direct, protected = total["lexical"], total["protected"]
    related = gpu["tasks"]["related"]["counts"]
    check(
        total["changed_pair"] == stats["new_pair"]
        and total["complete_losses"] == 0
        and total["complete_gains"] == stats["gains"] == related["complete_gains"]
        and total["exact_gains"] == 0 and related["protected"]["exact"] == 0
        and total["exact_losses"] == gpu["tasks"]["span"]["counts"]["exact_losses"]
        == direct["exact"] - protected["exact"] > 0
        and protected["complete_hits"] == stats["protected"]
        and direct["causal_nll"] > protected["causal_nll"],
        "revisit interpretation of the H100 protected pair",
    )
    for name, field, size in (("causal_nll", "causal_nll", 1), ("exact", "exact", 512),
                               ("complete", "complete_hits", 512)):
        e = delta[name]
        check(math.isclose(e["estimate"], (protected[field] - direct[field]) / size)
              and e["ci95"][0] <= e["estimate"] <= e["ci95"][1],
              "incorrect direction or denominator on H100s")

    def interval(v, factor=1, digits=3):
        def fmt(x):
            return f"{x * factor:.{digits}f}"

        lo, hi = v["ci95"]
        return f"{fmt(v['estimate'])} [{fmt(lo)}, {fmt(hi)}]"

    return {
        "INTERVENTIONS": "\n".join(rows),
        "LOSSDROP": interval(effects["learned_minus_oracle_causal_nll"]),
        "EXACTDROP": interval(effects["learned_minus_oracle_exact"], 100, 2),
        "DIRECTUPDATES": str(round(128 * linked["tasks"]["update"]["learned"]["exact"])),
        "FORCEDUPDATES": str(round(128 * linked["tasks"]["update"]["oracle"]["exact"])),
        "STARTEXACT": str(pre["live"]["exact"]),
        "SHIFTEXACT": str(shifted["live"]["exact"]),
        "SHIFTCOST": interval(rec["posthoc"]["paired"]["shifted_minus_original_live"]["causal_nll"]),
        "COMPLETEOLD": str(stats["lexical"]),
        "COMPLETENEW": str(stats["protected"]),
        "PAIRSHIFT": interval(coverage["linked"]["change"], 100, 2),
        "PAIRSCHANGED": str(stats["new_pair"]),
        "GPULIVE": str(direct["exact"]),
        "GPUPROTECTED": str(protected["exact"]),
        "GPUINDIRECT": str(related["complete_gains"]),
        "GPULOST": str(total["exact_losses"]),
        "GPUNLL": interval(delta["causal_nll"], 1, 4),
        "GPUEXACT": interval(delta["exact"], 100, 2),
        "CPULIVE": str(before["lexical"]["exact"]),
        "CPUPROTECTED": str(before["protected"]["exact"]),
        "CPULOST": str(before["exact_losses"]),
        "DIRECTNATIVE": str(bindings["original"]["learned"]["exact"]),
        "DIRECTFROZEN": str(bindings["original"]["frozen"]["exact"]),
        "UPDATEFROZEN": str(update["frozen"]["exact"]),
        "FIRSTNATIVE": str(q["overall"]["first_query"]["learned"]["exact"]),
        "FIRSTFROZEN": str(q["overall"]["first_query"]["frozen"]["exact"]),
    }


def build(base=BASE):
    end, weights, runs = load(base)
    last = end["measurements"][0]["language"]["metrics"]
    delta = end["context_short_minus_long"][0]
    weight = weights["linked_vs_reference"]["obj-a1r1-w5-s42"]["learned_causal_nll"]
    lines = []
    for (slot, run), label in zip(
        runs.items(), ["Scan", "Scan + copy", "Index + copy", "Lexical + copy"], strict=True
    ):
        dev = run["intervals"][-1]["development"]
        link = dev["linked"]["overall"]
        lines.append(
            f"{label} & {dev['causal']:.3f} & {link['learned']['causal_nll']:.3f} & {link['complete_hits']} & {link['learned']['exact']*512:.0f} "
            + r"\\"
        )
    template = (HERE / "routing_template.tex").read_text()
    history = [
        item["development"] for item in runs["17"]["intervals"] if item["development"]["retrieve"]
    ]
    check(len(history) == 3, "lexical history")
    tokens = {
        "ROWS": "\n".join(lines),
        "PILOTSHORT": f"{last['short']['nll']:.4f}",
        "PILOTFULL": f"{last['long']['nll']:.4f}",
        "PILOTDELTA": f"{-delta['estimate']:.4f}",
        "PILOTLO": f"{-delta['ci95'][1]:.4f}",
        "PILOTHI": f"{-delta['ci95'][0]:.4f}",
        "WEIGHTDELTA": f"{-weight['estimate']:.3f}",
        "WEIGHTLO": f"{-weight['ci95'][1]:.3f}",
        "WEIGHTHI": f"{-weight['ci95'][0]:.3f}",
        "QHIST": ", ".join(
            str(round(x["linked"]["overall"]["learned"]["exact"] * 512)) for x in history
        ),
        "PHIST": ", ".join(
            str(sum(x["domains"][d]["net"] for d in ("english", "chinese"))) for x in history
        ),
    }
    tokens.update(intervention_tokens(runs, base))
    for k, v in tokens.items():
        check("@" + k + "@" in template, "missing placeholder " + k)
        template = template.replace("@" + k + "@", v)
    import re

    check(not re.findall(r"@[A-Z]+@", template), "unresolved claim")
    return template


def draw(base=BASE):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, _, runs = load(base)
    table = runs["17"]["intervals"][-1]["development"]["linked"]["tasks"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "text.color": "#132e3c",
            "ytick.color": "#132e3c",
            "xtick.color": "#405466",
        }
    )
    fig, ax = plt.subplots(figsize=(3.35, 1.78))
    fig.subplots_adjust(left=0.182, right=0.93, bottom=0.21, top=0.81)
    for idx, t in enumerate(TASKS):
        row = table[t]
        check(row["queries"] == 128, "unbalanced task")
        for j, (value, clr, label) in enumerate(
            [
                (row["complete_hits"], "#afc2cf", "Complete evidence"),
                (round(row["learned"]["exact"] * 128), "#04695b", "Exact answer"),
            ]
        ):
            y = 3 - idx + 0.172 - j * 0.344
            ax.barh(y, value, height=0.30, color=clr, label=label if idx == 0 else None)
            ax.text(value + 2.1, y, str(value), va="center", ha="left", fontsize=7.1)
    ax.set_yticks([3, 2, 1, 0], ["Span", "Update", "Math", "Related"])
    ax.set_xlim(0, 139)
    ax.set_xticks([0, 32, 64, 96, 128])
    ax.set_ylim(-0.53, 3.55)
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.49, 1),
        frameon=False,
        fontsize=7.5,
        columnspacing=1.2,
        handlelength=1.05,
        handletextpad=0.45,
        borderaxespad=0.05,
    )
    ax.tick_params(axis="both", length=0, pad=3)
    ax.grid(axis="x", color="#dde5e8", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(
        ART / "routing.pdf",
        metadata={"CreationDate": None, "ModDate": None, "Creator": "matplotlib"},
    )
    plt.close(fig)


def verify(base=BASE):
    expected = build(base)
    check(expected == (ART / "routing.tex").read_text(), "regenerate the routing section")
    check((ART / "routing.pdf").read_bytes().startswith(b"%PDF"), "missing figure")
    return expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", action="store_true")
    if p.parse_args().render:
        (ART / "routing.tex").write_text(build())
        draw()
    verify()
    print(len(PINNED), "routing inputs and rendered text verified")
