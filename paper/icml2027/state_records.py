"""Reconstruct depth and state contrasts from authenticated development aggregates only."""

from pathlib import Path
import argparse
import hashlib
import json
import math
import re

from screen_records import ART, BASE, HERE, TASKS, check

LABELS = {
    17: "lexical",
    21: "local",
    31: "one",
    22: "persistent",
    23: "latent",
    24: "latent-persistent",
}
ARMS = {k: f"s{k}-{label}-s42.json" for k, label in LABELS.items()}
PAIR = {
    (a, b): f"trajectory-{a}-{b}.json"
    for a, b in ((31, 21), (21, 17), (22, 21), (23, 21), (24, 22), (24, 23))
}
INITIAL = "initial_weights/cpu.json"
TEACHER = "teacher-clock.json"
SOURCES = set(ARMS.values()) | set(PAIR.values()) | {INITIAL, TEACHER}
STEPS = ("128", "256", "384", "512")
LANG = ("english", "chinese")
DOMAINS = (*LANG, "math", "qa")


def digest(record):
    body = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def inputs(base):
    records = {}
    pins = {}
    for line in (ART / "state.sha256").read_text().splitlines():
        pin, name = line.split()
        check(name in SOURCES and name not in pins, "unexpected state inventory")
        path = (
            base.parents[1] / "experiments/icml2027" / name
            if name == INITIAL
            else base / "screens" / name
        )
        payload = path.read_bytes()
        check(hashlib.sha256(payload).hexdigest() == pin, "changed evidence for " + name)
        records[name] = json.loads(payload)
        pins[name] = pin
    check(set(pins) == SOURCES, "incomplete state inventory")
    return records, pins


def endpoint(r):
    return r["intervals"][-1]["development"]


def speed(r):
    return r["profiles"][0]["profile"]["training_throughput"]


def exact(dev):
    return int(dev["linked"]["overall"]["learned"]["exact"] * 512)


def validate_arms(arms, initial):
    check(
        initial["device"] == "cpu"
        and initial["seed"] == 42
        and not initial["trained"]
        and initial["evidence"] == "seeded-reconstruction",
        "wrong initialization evidence",
    )
    original = arms[17]["recipe"]
    reference = endpoint(arms[17])
    teacher = arms[23]["recipe"]["teacher_sha256"]
    check(
        teacher
        and original["architecture"]["retrieval"] == "lexical"
        and original["architecture"]["decoder"] == "diffusion"
        and original["architecture"]["hierarchy"]
        and original["pin_hours"] == [1.0],
        "wrong reference recipe",
    )
    for i, r in arms.items():
        recipe = r["recipe"]
        expected = dict(original, id=ARMS[i][:-5], architecture=dict(original["architecture"]))
        if i != 17:
            expected["architecture"].update(refinement="deterministic", rounds=1 if i == 31 else 2)
        if i in (22, 24):
            expected["architecture"]["location"] = "persistent"
        if i in (23, 24):
            expected["architecture"]["refinement"] = "diffusion"
            expected.update(state_weight=0.01, teacher_sha256=teacher)
        init = initial["arms"][str(i)]
        profile = r["profiles"][0]["profile"]
        check(
            recipe == expected
            and init["recipe"] == digest(recipe)
            and init["unique_parameters"] == r["params"]
            and initial["source"] == r["source"]
            and r["split"] == "development"
            and recipe["seed"] == r["seed"] == 42
            and r["status"] == "complete"
            and r["step"] == r["intervals"][-1]["last"] == 512
            and r["positions"] == 268435456
            and r["world"] == 8
            and profile["width"] == 16384
            and profile["measured"] == 100
            and profile["warmup"] == 20
            and r["teacher_params"] == (199635840 if i in (23, 24) else 0),
            "inconsistent run or initialization " + str(i),
        )
        for interval in r["intervals"]:
            d = interval["development"]
            check(
                d["span"] == 16384
                and d["split"] == r["split"]
                and d["panel"] == reference["panel"]
                and d["tokenizer"] == reference["tokenizer"]
                and interval["positions"] == 524288 * interval["last"]
                and d["causal"] == d["metrics"]["long"]["nll"],
                "unmatched language panel",
            )
            if d["retrieve"]:
                panel = d["linked"]
                counts = panel["overall"]
                check(
                    panel["bindings"] == reference["linked"]["bindings"]
                    and panel["panel"] == d["panel"]
                    and not panel["oracle"]
                    and not panel["head_off"]
                    and counts["queries"] == 512
                    and counts["tokens"] == 1999
                    and counts["documents"] == 32
                    and counts["complete_hits"] == 359
                    and set(panel["tasks"]) == set(TASKS)
                    and all(t["queries"] == 128 for t in panel["tasks"].values())
                    and sum(t["learned"]["exact"] * 128 for t in panel["tasks"].values())
                    == exact(d)
                    and all(
                        d["domains"][lang]["net"]
                        == d["domains"][lang]["exact"] - d["domains"][lang]["removed"]
                        for lang in LANG
                    ),
                    "unmatched answers",
                )
    check(len({r["checkpoint"] for r in arms.values()}) == len(arms), "repeated state checkpoint")
    for name, nchanged in {
        "17_21": 4,
        "21_31": 0,
        "21_22": 12,
        "21_23": 12,
        "22_24": 13,
        "23_24": 13,
    }.items():
        stats = initial["comparisons"][name]
        first, second = (initial["arms"][k] for k in name.split("_"))
        check(
            stats["common"] + stats["first_unpaired"] == first["tensors"]
            and stats["common"] + stats["second_unpaired"] == second["tensors"]
            and stats["changed"] == nchanged
            and stats["identical"]
            == (first["fingerprint"] == second["fingerprint"])
            == (nchanged == 0),
            "revisit initialization claim",
        )
    check(
        initial["comparisons"]["21_31"]["common"] == 228
        and arms[21]["params"] == arms[31]["params"] == 200198305
        and arms[21]["trainable"] == arms[31]["trainable"],
        "depth comparison requires matched weights",
    )


def check_estimate(result, value):
    lo, hi = result["ci95"]
    check(
        math.isclose(result["estimate"], value, abs_tol=1e-9)
        and math.isfinite(lo)
        and math.isfinite(hi)
        and lo <= result["estimate"] <= hi,
        "inconsistent paired estimate",
    )


def compare_language(effect, a, b):
    change = {}
    for length in ("long", "short"):
        key = length + "_nll"
        change[length] = a["metrics"][length]["nll"] - b["metrics"][length]["nll"]
        check_estimate(effect[key], change[length])
        for d in DOMAINS:
            delta = a["domains"][d][length]["nll"] - b["domains"][d][length]["nll"]
            check(math.isclose(effect[key]["domains"][d], delta, abs_tol=1e-9), "domain mismatch")
    check_estimate(effect["change_in_context_benefit"], change["short"] - change["long"])


def validate_pair(pair, curve, arms, pins):
    clock = curve["first_clock"]
    check(
        set(curve["common"]) == set(STEPS)
        and curve["draws"] == 10000
        and curve["exploratory"]
        and curve["split"] == "development"
        and curve["seed"] == 42
        and clock["threshold_hours"] == 1
        and clock["excludes_teacher_preparation"]
        and curve["endpoint"]["language"] == curve["common"]["512"]["first_minus_second"],
        "trajectory protocol",
    )
    panels = []
    for role, i in zip(("first", "second"), pair, strict=True):
        run = arms[i]
        tick = clock[role]
        check(
            curve[role + "_report"] == pins[ARMS[i]]
            and curve[role] == run["recipe"]["id"]
            and tick["teacher"] == (i in (23, 24))
            and tick["step"] * 524288 == tick["positions"]
            and tick["hours"] > 1.02,
            "trajectory source or cost",
        )
        pool = {str(item["last"]): item["development"] for item in run["intervals"]}
        pool["clock"] = pool[str(tick["step"])]
        panels.append(pool)
        for step, view in [
            *((k, v[role]) for k, v in curve["common"].items()),
            ("clock", clock["measurements"][role]),
        ]:
            d = pool[step]
            check(
                d["causal"] == view["long_nll"]
                and d["metrics"]["short"]["nll"] == view["short_nll"],
                "trajectory scores",
            )
            if step in ("512", "clock"):
                check(
                    view["correct"] == exact(d)
                    and view["complete"] == 359
                    and all(view["net"][l] == d["domains"][l]["net"] for l in LANG),
                    "answer mismatch",
                )
    a, b = panels
    for k in STEPS:
        compare_language(curve["common"][k]["first_minus_second"], a[k], b[k])
    compare_language(clock["effects"]["language"], a["clock"], b["clock"])
    for key, effects in (("512", curve["endpoint"]), ("clock", clock["effects"])):
        check_estimate(effects["linked"]["learned_exact"], (exact(a[key]) - exact(b[key])) / 512)
        diff = sum(a[key]["domains"][l]["net"] - b[key]["domains"][l]["net"] for l in LANG)
        check_estimate(effects["single_key"]["net"], diff / 40)


def interval(v, factor=1, n=4):
    a, b = sorted(k * factor for k in v["ci95"])
    return f"{factor*v['estimate']:.{n}f} [{a:.{n}f}, {b:.{n}f}]"


def draw(base=BASE):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, pairs, _, _ = load(base)
    curve = pairs[31, 21]
    rows = curve["common"]
    timed = curve["first_clock"]["measurements"]
    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "paired-development-16k",
        }
    )
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(4.25, 2.12), gridspec_kw={"width_ratios": [1.24, 1]}
    )
    labels = []
    xs = [int(k) for k in STEPS]
    for axis in (ax, bx):
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DFE6E9", linewidth=0.65)
        axis.tick_params(length=0, pad=3, colors="#2D4050")
    for role, name, color, marker, shift in [
        ("first", "One update", "#7C526D", "s", -0.18),
        ("second", "Two updates", "#00766C", "o", 0.18),
    ]:
        ys = [rows[k][role]["long_nll"] for k in STEPS]
        (line,) = ax.plot(
            xs, ys, color=color, marker=marker, linewidth=1.7, markersize=4, label=name
        )
        labels.append(line)
        exact = [timed[role]["correct"], rows["512"][role]["correct"]]
        bars = bx.bar([1 + shift, 2 + shift], exact, width=0.32, color=color)
        bx.bar_label(bars, padding=2, color=color, fontsize=7.8)
    ax.set(xticks=xs, ylim=(7.0, 7.34), yticks=[7, 7.1, 7.2, 7.3])
    ax.set_title("Causal loss at 16K", loc="left", fontweight="bold", fontsize=8.7)
    ax.set_xlabel("Training update", fontsize=8)
    bx.set(xticks=[1, 2], yticks=[0, 100, 200], ylim=(0, 290), xlim=(0.48, 2.52))
    bx.set_xticklabels(["Early alarm", "Step 512"])
    bx.set_title("Exact of 512", loc="left", fontweight="bold", fontsize=8.7)
    fig.legend(
        handles=labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        handlelength=2.1,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.71, bottom=0.23, wspace=0.35)
    fig.savefig(
        ART / "state.pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"}
    )
    fig.savefig(ART / "state.svg", metadata={"Date": None, "Creator": "Matplotlib"})
    svg = ART / "state.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def load(base=BASE):
    data, pins = inputs(base)
    arms = {i: data[name] for i, name in ARMS.items()}
    pairs = {key: data[name] for key, name in PAIR.items()}
    initial = data[INITIAL]
    validate_arms(arms, initial)
    for key, curve in pairs.items():
        validate_pair(key, curve, arms, pins)
    t = data[TEACHER]
    check(
        t["protocol"] == "latent-preparation-v1"
        and t["split"] == "training"
        and t["seed"] == 42
        and t["step"] == 128
        and t["world"] == 8
        and t["positions"] == 67108864
        and t["clock"] == "trainer-after-update-before-save"
        and not t["includes_student_forward"]
        and 0 < t["teacher_hours"] < 1
        and all(t["checkpoint"] == arms[i]["recipe"]["teacher_sha256"] for i in (23, 24))
        and t["student_reports"] == {arms[i]["recipe"]["id"]: pins[ARMS[i]] for i in (23, 24)},
        "inconsistent teacher accounting",
    )
    return arms, pairs, initial, t


def interpolate(name, tokens):
    source = (HERE / (name + "_template.tex")).read_text()
    for key, val in tokens.items():
        marker = "@" + key + "@"
        check(marker in source, "missing value " + key)
        source = source.replace(marker, str(val))
    check(not re.findall(r"@[A-Z]+@", source), "unresolved state value")
    return source


def gain(arms):
    return f"{100*(1-endpoint(arms[21])['causal']/endpoint(arms[31])['causal']):.2f}"


def build(base=BASE):
    arms, pairs, initial, t = load(base)
    depth = pairs[31, 21]
    clock = depth["first_clock"]
    delta = depth["endpoint"]
    language = delta["language"]
    h = clock["effects"]["linked"]["learned_exact"]
    one, two = endpoint(arms[31]), endpoint(arms[21])
    a, b = clock["first"], clock["second"]
    latent = pairs[23, 21]["endpoint"]
    combined = pairs[24, 23]["endpoint"]
    carry = pairs[24, 22]["endpoint"]
    deterministic = pairs[22, 21]["endpoint"]
    no_cell = pairs[21, 17]
    check(
        all(p["first"]["long_nll"] > p["second"]["long_nll"] for p in depth["common"].values())
        and all(x > 0 for x in language["long_nll"]["domains"].values())
        and language["short_nll"]["estimate"] > 0
        and 0 < language["short_nll"]["estimate"] / language["long_nll"]["estimate"] < 1
        and language["change_in_context_benefit"]["ci95"][0]
        < 0
        < language["change_in_context_benefit"]["ci95"][1]
        and h["ci95"][1] < 0
        and exact(one) > exact(two)
        and speed(arms[31]) > speed(arms[21])
        and delta["linked"]["learned_exact"]["ci95"][0]
        < 0
        < delta["linked"]["learned_exact"]["ci95"][1]
        and all(
            endpoint(r)["causal"] > endpoint(r)["metrics"]["short"]["nll"] for r in arms.values()
        )
        and all(
            endpoint(r)["linked"]["tasks"][k]["learned"]["exact"] == 0
            for r in arms.values()
            for k in ("math", "related")
        )
        and all(endpoint(arms[i])["domains"]["english"]["net"] < 2 for i in (23, 24))
        and latent["language"]["long_nll"]["estimate"] > 0
        and combined["language"]["long_nll"]["estimate"] < 0
        and deterministic["language"]["long_nll"]["estimate"] > 0
        and no_cell["first_clock"]["effects"]["linked"]["learned_exact"]["estimate"]
        < 0
        < no_cell["endpoint"]["linked"]["learned_exact"]["estimate"],
        "revisit interpretation of state contrasts",
    )
    main = interpolate(
        "state",
        {
            "PARAMS": f"{arms[31]['params']:,}",
            "TENSORS": initial["comparisons"]["21_31"]["common"],
            "ONE": f"{one['causal']:.4f}",
            "TWO": f"{two['causal']:.4f}",
            "GAIN": gain(arms),
            "LONG": interval(language["long_nll"]),
            "SHORT": interval(language["short_nll"]),
            "BENEFIT": interval(language["change_in_context_benefit"], -1),
            "COVERAGE": one["linked"]["overall"]["complete_hits"],
            "EXACTONE": exact(one),
            "EXACTTWO": exact(two),
            "EXACT": interval(delta["linked"]["learned_exact"], -100, 2),
            "NET": interval(delta["single_key"]["net"], -100, 1),
            "SLOW": f"{100*(1-speed(arms[21])/speed(arms[31])):.2f}",
            "ALARM": interval(h, -100, 2),
            "STEPS": f"{a['step']} and {b['step']}",
            "HOURS": f"{a['hours']:.4f} and {b['hours']:.4f}",
            "LATENT": interval(latent["language"]["long_nll"]),
            "REDUCTION": interval(combined["language"]["long_nll"], -1),
            "CHANGE": interval(combined["linked"]["learned_exact"], 100, 2),
        },
    )
    rows = []
    for i, name in [
        (17, "No cell"),
        (31, "Local, one update"),
        (21, "Local, two updates"),
        (22, "Persistent"),
        (23, "Local latent"),
        (24, "Persistent latent"),
    ]:
        run = arms[i]
        panel = endpoint(run)
        tasks = panel["linked"]["tasks"]
        net = "/".join(str(panel["domains"][l]["net"]) for l in LANG)
        hours = run["trainer_gpu_hours"] + (t["teacher_hours"] if i in (23, 24) else 0)
        rows.append(
            " & ".join(
                [
                    name,
                    f"{run['params']:,}",
                    f"{panel['metrics']['short']['nll']:.4f}",
                    f"{panel['causal']:.4f}",
                    str(exact(panel)),
                    *(str(round(128 * tasks[k]["learned"]["exact"])) for k in ("span", "update")),
                    net,
                    f"{speed(run):,.0f}",
                    f"{hours:.4f}",
                ]
            )
            + r" \\"
        )
    detail = interpolate(
        "state_detail",
        {
            "TABLEROWS": "\n".join(rows),
            "EXTRA": f"{arms[21]['params']-arms[17]['params']:,}",
            "BASELOSS": interval(no_cell["endpoint"]["language"]["long_nll"], -1),
            "BASEEXACT": interval(no_cell["endpoint"]["linked"]["learned_exact"], 100, 2),
            "BASEALARM": interval(
                no_cell["first_clock"]["effects"]["linked"]["learned_exact"], 100, 2
            ),
            "BASECHANGED": initial["comparisons"]["17_21"]["changed"],
            "PERSISTLOSS": interval(deterministic["language"]["long_nll"]),
            "PERSISTEXACT": interval(deterministic["linked"]["learned_exact"], 100, 2),
            "TEACHERSTEP": t["step"],
            "PREP": f"{t['teacher_hours']:.4f}",
            "LOCALCHANGE": interval(latent["linked"]["learned_exact"], 100, 2),
            "PERSISTDELTA": interval(carry["language"]["long_nll"]),
            "CONTEXT": interval(carry["language"]["change_in_context_benefit"]),
            "PERSISTCHANGE": interval(carry["linked"]["learned_exact"], 100, 3),
            "LOCALWEIGHTS": initial["comparisons"]["21_22"]["changed"],
            "BOTHWEIGHTS": initial["comparisons"]["22_24"]["changed"],
        },
    )
    return main, detail


def verify_abstract(main, base=BASE):
    arms, _, _, _ = load(base)
    replay = json.loads((base / "screens/conditional-h100.json").read_bytes())
    stats = replay["results"]["linked"]["overall"]["counts"]
    abstract = " ".join(main.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].split())
    check(f"reduced causal text loss by {gain(arms)}" + r"\% at 16K" in abstract,
          "abstract disagrees with the pinned depth comparison")
    # The detailed pilot counts now appear in the body. Verify the exact
    # numerical claims in the rendered inserts against the original sources.
    check(all(r"\input{results/" + k + "}" in main for k in ("routing", "state")),
          "missing body comparisons")
    routing, state = (" ".join((ART / name).read_text().split())
                      for name in ("routing.tex", "state.tex"))
    check((f"Exact answers fell from {stats['lexical']['exact']} "
           f"to {stats['protected']['exact']}") in routing
          and f"of {stats['queries']}" in routing
          and f"None of the {stats['complete_gains']} newly complete indirect queries" in routing,
          "linked evidence differs from the pinned H100 replay")
    check((f"One update produced {exact(endpoint(arms[31]))} exact answers "
           f"and two produced {exact(endpoint(arms[21]))}.") in state
          and "Both models incurred higher loss with the longer prefix" in state,
          "depth controls differ from the pinned pilot")


def verify(base=BASE):
    main, detail = build(base)
    check(
        main == (ART / "state.tex").read_text()
        and detail == (ART / "state_detail.tex").read_text(),
        "rebuild state inserts",
    )
    for suffix, pin in (
        ("pdf", "38d133db9aeece882fef9e29fd66b15ad0ec4862ef7b56b2b64ec3c6be21facb"),
        ("svg", "8c2a8c14d1e2454e81f1bc173c75b4982dc8f8e4ba4e6cf57af4dcf33f87e41b"),
    ):
        check(
            hashlib.sha256((ART / ("state." + suffix)).read_bytes()).hexdigest() == pin,
            "changed state figure, inspect output before repinning",
        )
    svg = (ART / "state.svg").read_text()
    arms, pairs, _, _ = load(base)
    chart = pairs[31, 21]
    for key in ("first", "second"):
        for n in [
            chart["common"]["512"][key]["correct"],
            chart["first_clock"]["measurements"][key]["correct"],
        ]:
            check(">" + str(n) + "</text>" in svg, "wrong bar label")
    check("One update" in svg and "Two updates" in svg, "wrong depth figure")
    return main + "\n" + detail


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        main, detail = build()
        (ART / "state.tex").write_text(main)
        (ART / "state_detail.tex").write_text(detail)
        draw()
    verify()
