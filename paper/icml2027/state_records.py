"""Render the first 16K state comparison from five immutable public aggregates."""

from pathlib import Path
import argparse
import hashlib
import json
import math
import re

from screen_records import ART, BASE, HERE, check

STATE = ("trajectory-21-17.json", "s21-local-s42.json", "s17-lexical-s42.json")
PERSISTENT = ("trajectory-22-21.json", "s22-persistent-s42.json", STATE[1])
STEPS = ("128", "256", "384", "512")


def load(base=BASE, *, persistent=False):
    files = PERSISTENT if persistent else STATE
    pins = {path: key for key, path in
            (line.split() for line in (ART / "state.sha256").read_text().splitlines())}
    check(set(pins) == set(STATE + PERSISTENT), "wrong state inventory")
    rows = []
    for name in files:
        raw = (base / "screens" / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == pins[name], "changed state report")
        rows.append(json.loads(raw))
    curve, candidate, control = rows
    check(set(curve["common"]) == set(STEPS) and curve["draws"] == 10000
          and curve["exploratory"] and curve["split"] == "development", "wrong comparison")
    for key, report, file in zip(("first", "second"), rows[1:], files[1:], strict=True):
        check(curve[key + "_report"] == pins[file]
              and report["recipe"]["id"] == curve[key] == file[:-5]
              and report["step"] == 512 and report["positions"] == 268435456
              and report["seed"] == curve["seed"] == 42 and report["world"] == 8
              and report["split"] == curve["split"] and report["status"] == "complete",
              "unverified endpoint")
        times = {str(i["last"]): i["development"] for i in report["intervals"]}
        tick = curve["first_clock"][key]
        for ref, part in [
            *((k, v[key]) for k, v in curve["common"].items()),
            (str(tick["step"]), curve["first_clock"]["measurements"][key]),
        ]:
            panel = times[ref]
            check(panel["causal"] == part["long_nll"]
                  and panel["metrics"]["short"]["nll"] == part["short_nll"], "text mismatch")
            if "correct" in part:
                link = panel["linked"]["overall"]
                check(part["correct"] == 512 * link["learned"]["exact"]
                      and part["complete"] == link["complete_hits"] == 359
                      and all(part["net"][k] == panel["domains"][k]["net"]
                              for k in ("english", "chinese")), "answer mismatch")
    cfg = lambda r: {k: v for k, v in r["recipe"].items() if k not in ("id", "architecture")}
    change = dict(location="persistent") if persistent else dict(refinement="deterministic", rounds=2)
    check(cfg(candidate) == cfg(control)
          and candidate["recipe"]["architecture"] == dict(control["recipe"]["architecture"], **change)
          and candidate["source"] == control["source"]
          and curve["endpoint"]["language"] == curve["common"]["512"]["first_minus_second"]
          and curve["first_clock"]["billed_ratio"] <= 1.02, "comparison design")
    return rows


def build(base=BASE):
    curve, cand, ctrl = load(base)
    clock = curve["first_clock"]
    h = clock["measurements"]
    final = curve["common"]["512"]
    delta = curve["endpoint"]
    ca, co = (v["profiles"][0]["profile"]["training_throughput"] for v in (cand, ctrl))
    p, q = (final[k]["long_nll"] for k in ("first", "second"))
    lang = delta["language"]["long_nll"]
    exact = delta["linked"]["learned_exact"]
    check(math.isclose(p - q, lang["estimate"]) and p < q and ca < co
          and exact["estimate"] == (final["first"]["correct"] - final["second"]["correct"]) / 512
          and h["first"]["correct"] < h["second"]["correct"]
          and final["first"]["correct"] > final["second"]["correct"]
          and all(t < 0 for t in lang["domains"].values()), "revise state interpretation")

    def interval(v, f, n):
        a, b = sorted(k*f for k in v["ci95"])
        return f"{f*v['estimate']:.{n}f} [{a:.{n}f}, {b:.{n}f}]"

    carry, extra, same = load(base, persistent=True)
    last = carry["common"]["512"]
    cost = carry["first_clock"]
    delta_carry = carry["endpoint"]
    gain = delta_carry["linked"]["learned_exact"]
    diff = delta_carry["language"]["long_nll"]
    alarm = clock["effects"]["linked"]["learned_exact"]
    check(same == cand and all(x > 0 for x in diff["domains"].values())
          and diff["ci95"][0] > 0 and gain["ci95"][0] <= 0 <= gain["ci95"][1]
          and diff["estimate"] == last["first"]["long_nll"] - last["second"]["long_nll"]
          and gain["estimate"] == (last["first"]["correct"] - last["second"]["correct"]) / 512
          and cost["effects"]["language"]["long_nll"]["estimate"] < 0
          and all(1.02 < clock[role]["hours"] for role in ("first","second")),
          "revisit cost and persistent state description")
    tokens = {
        "EXACTALARM": interval(alarm, 100, 2),
        "ALARMLOSS": interval(cost["effects"]["language"]["long_nll"], 1, 4),
        "CARRYCOST": interval(diff, 1, 4),
        "CARRYEXACT": interval(gain, 100, 2),
        "CARRYNUM": str(last["first"]["correct"]),
        "CARRYLOSS": f"{last['first']['long_nll']:.4f}",
        "CARRYEXTRA": f"{extra['params']-same['params']:,}",
        "PARAMS": f"{cand['params'] - ctrl['params']:,}",
        "NEW": f"{p:.4f}", "OLD": f"{q:.4f}",
        "GAIN": f"{100 * (1 - p/q):.2f}",
        "LOSS": interval(lang, -1, 4),
        "DELTA": interval(exact, 100, 2),
        "COST": f"{100 * (1 - ca/co):.2f}",
        "CONTEXT": interval(delta["language"]["change_in_context_benefit"], 1, 4),
        "CLOCK": f"{clock['first']['hours']:.3f} and {clock['second']['hours']:.3f}",
        "UPDATES": f"{clock['first']['step']} and {clock['second']['step']}",
        "ANS": f"{h['first']['correct']} versus {h['second']['correct']}",
        "FINAL": f"{final['first']['correct']} versus {final['second']['correct']}",
        "NET": " and ".join(str(final["first"]["net"][k]) for k in ("english", "chinese")),
    }
    source = (HERE / "state_template.tex").read_text()
    for key, val in tokens.items():
        check("@" + key + "@" in source, "missing value " + key)
        source = source.replace("@" + key + "@", val)
    check(not re.findall(r"@[A-Z]+@", source), "unresolved state value")
    return source


def draw(base=BASE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve, _, _ = load(base)
    rows = curve["common"]
    timed = curve["first_clock"]["measurements"]
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "paired-development-16k"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(4.25, 2.12), gridspec_kw={"width_ratios": [1.24, 1]})
    labels = []
    xs = [int(k) for k in STEPS]
    for axis in (ax, bx):
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DFE6E9", linewidth=.65)
        axis.tick_params(length=0, pad=3, colors="#2D4050")
    for role, name, color, marker, shift in [
        ("second", "One pass", "#7C526D", "s", -.18),
        ("first", "Two updates", "#00766C", "o", .18),
    ]:
        ys = [rows[k][role]["long_nll"] for k in STEPS]
        line, = ax.plot(xs, ys, color=color, marker=marker, linewidth=1.7, markersize=4, label=name)
        labels.append(line)
        exact = [timed[role]["correct"], rows["512"][role]["correct"]]
        bars = bx.bar([1 + shift, 2 + shift], exact, width=.32, color=color)
        bx.bar_label(bars, padding=2, color=color, fontsize=7.8)
    ax.set(xticks=xs, ylim=(7., 7.55), yticks=[7, 7.15, 7.30, 7.45])
    ax.set_title("Causal loss at 16K", loc="left", fontweight="bold", fontsize=8.7)
    ax.set_xlabel("Training update", fontsize=8)
    bx.set(xticks=[1, 2], yticks=[0, 100, 200], ylim=(0, 290), xlim=(.48, 2.52))
    bx.set_xticklabels(["First clock", "Step 512"])
    bx.set_title("Exact of 512", loc="left", fontweight="bold", fontsize=8.7)
    fig.legend(handles=labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, 1.03), handlelength=2.1)
    fig.subplots_adjust(left=.092, right=.987, top=.711, bottom=.229, wspace=.38)
    fig.savefig(ART / "state.pdf", metadata={"CreationDate": None, "ModDate": None,
                                            "Creator": "Matplotlib"})
    fig.savefig(ART / "state.svg", metadata={"Date": None, "Creator": "Matplotlib"})
    svg = ART / "state.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def verify(base=BASE):
    source = build(base)
    check(source == (ART / "state.tex").read_text(), "rebuild state section")
    check((ART / "state.pdf").read_bytes().startswith(b"%PDF"), "missing state figure")
    return source


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        (ART / "state.tex").write_text(build())
        draw()
    verify()
