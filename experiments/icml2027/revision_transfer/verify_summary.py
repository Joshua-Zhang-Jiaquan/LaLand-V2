"""Verify the published 8,834 aggregates without importing the training runtime.

Intervals are pinned and checked against the corresponding point estimates.
Their resampling requires private per-document observations.
"""

import json
from math import fsum, isclose, isfinite
from runpy import run_path

import verify

HERE = verify.HERE
TEXT = HERE.parent / "shared_text"
COST = HERE.parent / "efficiency_v4"
ARMS = {"F1", "F2", "H1", "H2"}
DOMAINS = {"english", "chinese", "math", "qa"}
STEP = 8834
POSITIONS = 8833 * 16384 * 32 + 15936 * 16
PINS = {
    HERE / "evidence/language-8834.json": "93717cecb1af15c45919818d50ef45a026878cc714bea4102568f37cd90aac2b",
    TEXT / "step-8834.json": "bb4e3d31d3171dd9be933db13f2591bcdbb461560d5a9410e2c3ac3b826a2edd",
    TEXT / "paired-8834.json": "abc6d0b0d947a2aeadf5dd4b47d177cfc79a67bb86a00963f371591c1c44f620",
    COST / "steady-8834.json": "6b255f997412a2bc873afd28032fc44e0734a93c8388af4d876201a6a64fd059",
    COST / "through-8834.json": "eda974ad99f6e50692eaa31d244c564c1f44b56a8aa0afce8beca3b15fa01cd8",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def close(x, y):
    require(isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), f"disagreement {x} vs {y}")


def interval(point, bounds):
    lo, hi = bounds
    require(isfinite(lo) and lo <= point <= hi and isfinite(hi), "unexpected interval")


def revisions(m):
    require(m["support"] == dict(both=111, latest_only=10, stale_only=1, neither=6), "support")
    for key, docs, n in (("linked", 8, 128), ("direct", 40, 40)):
        layout = m[key]
        obs = layout["observed"]
        require(layout["documents"] == docs and layout["questions"] == n, key)
        require(obs.keys() == ARMS and layout["effects"].keys() == m["costs"].keys(), key)
        for arm, row in obs.items():
            require(sum(row["total"].values()) == n, "answer count")
            for outcome, count in row["total"].items():
                require(sum(x[outcome] for x in row["languages"].values()) == count, "language count")
                if key == "linked":
                    bins = m["by_support"]
                    require(sum(group[arm][outcome] for group in bins.values()) == count, "coverage")
                    for k, size in m["support"].items():
                        require(sum(bins[k][arm].values()) == size, "support partition")
        for pair, effects in layout["effects"].items():
            a, b = (obs[name] for name in pair.split("_vs_"))
            for field, outcome, sign in (("latest_gain", "latest", 1), ("stale_reduction", "stale", -1)):
                e = effects[field]
                require(e["better"] + e["equal"] + e["worse"] == n, "paired totals")
                close(e["gain"], (e["better"] - e["worse"]) / n)
                close(e["gain"], sign * (a["total"][outcome] - b["total"][outcome]) / n)
                for lang in ("english", "chinese"):
                    delta = a["languages"][lang][outcome] - b["languages"][lang][outcome]
                    close(e["languages"][lang], sign * delta / (n // 2))
                interval(e["gain"], e["interval"])


def language(m, report):
    readers, effects = m["readers"], report["effects"]
    require(report["metrics"] == readers and readers.keys() == ARMS, "language identities")
    require(report["documents"] == 236 and len(effects) == 16, "language scope")
    for key, e in effects.items():
        require(e["domains"].keys() == DOMAINS and e["positive"] + e["negative"] <= 236, key)
        close(e["mean"], fsum(e["domains"].values()) / 4)
        interval(e["mean"], e["interval"])
    for arm, r in readers.items():
        require(r["blocked"] is False, "blocked reader")
        close(effects["context_" + arm]["mean"], r["nll_4k"] - r["nll_16k"])
        close(m["context_gain"][arm], effects["context_" + arm]["mean"])
    for pair, cost in m["costs"].items():
        a, b = pair.split("_vs_")
        close(cost["relative_update_time"], readers[a]["update_hours"] / readers[b]["update_hours"])
        for width in ("4k", "16k"):
            k = "nll_" + width
            close(cost["lower_" + k], readers[b][k] - readers[a][k])
            if pair + "_" + width in effects:
                close(effects[pair + "_" + width]["mean"], cost["lower_" + k])
        if pair + "_extra_context" in effects:
            extra = effects[pair + "_extra_context"]
            close(extra["mean"], m["context_gain"][a] - m["context_gain"][b])
            for d in DOMAINS:
                domain = {k: v["domains"][d] for k, v in effects.items()}
                close(extra["domains"][d], domain["context_" + a] - domain["context_" + b])
                close(extra["domains"][d], domain[pair + "_16k"] - domain[pair + "_4k"])


def shared(m, text, paired):
    prior = json.loads((TEXT / "step-6144.json").read_bytes())["reference"]
    old = json.loads((TEXT / "paired-6144.json").read_bytes())
    pair = run_path(str(TEXT / "compare.py"))["pair"]
    ref = dict(prior, **prior["registration"]["info"])
    require(text["reference"] == prior and pair(text["readers"], prior, ref, m) == text, "BPB panel")
    files = ("paired.py", "compare.py", "restart.py", "reader_restart.py", "__init__.py")
    hashes = [verify.digest((TEXT / name).read_bytes()) for name in files]
    source = verify.digest(json.dumps(hashes, separators=(",", ":")).encode())
    require(paired["implementation"] == source == old["implementation"], "paired scorer")
    require(paired["inputs"] == PINS[TEXT / "step-8834.json"], "wrong paired input")
    require(paired["reference"] == prior["receipt"] and paired["panel"] == prior["panel"], "reference")
    require(paired["documents"] == 16 and paired["target_bytes"] == 15312, "byte denominator")
    require(paired["receipts"].keys() == ARMS and len(set(paired["receipts"].values())) == 4, "receipts")
    scores = dict(text["readers"])
    scores.update({name + "_off": v["copy_off"] for name, v in text["readers"].items()})
    scores["Qwen3.5-4B"] = prior
    require(paired["models"].keys() == scores.keys(), "wrong models")
    for name, row in paired["models"].items():
        close(row["bpb"], scores[name]["macro_bpb"])
        interval(row["bpb"], row["ci95"])
    require(paired["differences"].keys() == old["differences"].keys(), "wrong contrasts")
    for key, effect in paired["differences"].items():
        a, b = (scores[name] for name in key.split("_minus_"))
        close(effect["change"], a["macro_bpb"] - b["macro_bpb"])
        interval(effect["change"], effect["ci95"])
        for d in DOMAINS:
            close(effect["by_domain"][d], a["domains"][d]["bpb"] - b["domains"][d]["bpb"])


def efficiency(m, text, steady, total, hours):
    previous = json.loads((COST / "steady-7424.json").read_bytes())
    code = b"".join((COST / n).read_bytes() for n in ("steady.py", "cost.py", "measure.py"))
    require(steady["implementation"] == previous["implementation"] == verify.digest(code), "clock source")
    require(steady["through"] == total["through"] == STEP and steady["cards_per_job"] == 8, "jobs")
    require(steady["arms"].keys() == total["measured"].keys() == ARMS, "clock roster")
    for arm, window in steady["arms"].items():
        row = total["measured"][arm]
        ident = text["readers"][arm]["identity"]
        require(window["checkpoint"] == ident["checkpoint"], "mixed weights")
        for k in ("release", "source"):
            require(window[k] == row[k] == ident[k] == previous["arms"][arm][k], k)
        require(window["first"] == 8707 and window["last"] == STEP and window["updates"] == 128, "window")
        require(window["positions"] == POSITIONS - 8706 * 16384 * 32, "adjusted final batch")
        seconds = window["mean_seconds"] * 128
        close(window["hours"], 8 * seconds / 3600)
        close(window["positions_per_second"], window["positions"] / seconds)
        for k in ("credited_hours", "trainer_hours", "positions"):
            require(row[k] == window["through_" + k] > previous["arms"][arm]["through_" + k], k)
        require(row["positions"] == POSITIONS, "training positions")
        close(row["credited_hours"], m["readers"][arm]["update_hours"])
        stage = row["stages"]["16384"]
        require(stage["credited_updates"] == STEP and stage["credited_hours"] == row["credited_hours"], arm)
    for k in ("credited_hours", "trainer_hours"):
        close(steady[k], fsum(v[k] for v in total["measured"].values()))
    close(steady["credited_hours"], hours)
    for family in ("F", "H"):
        pair = family + "2_vs_" + family + "1"
        close(total["update_time_ratio"][family], m["costs"][pair]["relative_update_time"])
    project = run_path(str(COST / "cost.py"))["project"]
    rows = {k: dict(v, stages={16384: v["stages"]["16384"]}) for k, v in total["measured"].items()}
    projected = project(rows, STEP, billed_ratio=1.25)
    require(json.loads(json.dumps(projected)) == total["sensitivity"], "forecast changed")


def main():
    series = verify.check()
    m = series["milestones"][-1]
    rows = {}
    for path, pin in PINS.items():
        raw = path.read_bytes()
        require(verify.digest(raw) == pin, path.name)
        rows[path.name] = json.loads(raw)
    (report,) = rows["language-8834.json"]
    text, paired = rows["step-8834.json"], rows["paired-8834.json"]
    require(m["positions"] == report["positions"] == POSITIONS, "positions")
    require(report["step"] == paired["step"] == STEP, "step")
    for key in ("registration", "panel"):
        require(series[key] == report[key], "different registration")
    for row in (series, report, paired):
        require(row["split"] == "development" and row["draws"] == 10000 and row["seed"] == 42, "scope")
    revisions(m)
    language(m, report)
    shared(m, text, paired)
    efficiency(m, text, rows["steady-8834.json"], rows["through-8834.json"], report["update_hours"])
    print("Six aggregates agree at update 8,834. Private bootstrap draws were not replayed.")


if __name__ == "__main__":
    main()
