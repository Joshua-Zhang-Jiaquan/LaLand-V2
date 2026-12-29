"""Recompute the full paired factorial and audit the synthetic operator appendix."""

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

import decoder_records as decoder
import state_records as state
from screen_records import ART, BASE, check

AXES = ["flat", "ar", "loop"]
FLAT = {
    27: "s27-flat-s42.json",
    28: "s28-flat-loop-s42.json",
    29: "s29-flat-ar-s42.json",
    30: "s30-flat-ar-loop-s42.json",
}
NAMES = {**decoder.ARMS, **FLAT}
MATCHES = tuple(zip(decoder.CELLS, FLAT, strict=True))
BITS = {
    i: list(bits)
    for i, bits in zip((*decoder.CELLS, *FLAT), product((0, 1), repeat=3), strict=True)
}
# The last four weights in each main contrast have the same orientation as
# the first four, except when differencing across stacks.
MARGINALS = {
    "flat": [-1, -1, -1, -1, 1, 1, 1, 1],
    "ar": [-1, -1, 1, 1, -1, -1, 1, 1],
    "loop": [-1, 1, -1, 1, -1, 1, -1, 1],
    "flat:ar": [1, 1, -1, -1, -1, -1, 1, 1],
    "flat:loop": [1, -1, 1, -1, -1, 1, -1, 1],
    "ar:loop": [1, -1, -1, 1, 1, -1, -1, 1],
    "flat:ar:loop": [-1, 1, 1, -1, 1, -1, -1, 1],
}
PAIRS = {
    **decoder.EDGES,
    (28, 27): "loop",
    (30, 29): "loop",
    (29, 27): "ar",
    (30, 28): "ar",
    **{(b, a): "flat" for a, b in MATCHES},
}
TERMS = {
    **{
        key: [w / (2 ** (2 - key.count(":"))) for w in weights]
        for key, weights in MARGINALS.items()
    },
    **{
        f"{name}-{i}-{j}": [int(k == i) - int(k == j) for k in BITS]
        for (i, j), name in PAIRS.items()
    },
}
SAFETY = "qualification/memory-65k/summary.json"
SAFETY_SOURCE = "3fecb7321017d9a82e108bb7b927a98400675326d02623a5ed27b258f136078a"
SOURCES = {
    SAFETY,
    "screens/factorial-full.json",
    "screens/timing-full.json",
    *("screens/" + name for name in FLAT.values()),
    *(f"screens/trajectory-{i}-{j}.json" for i, j in PAIRS if i in FLAT),
}


def inputs(base=BASE):
    data, pins = decoder.inputs(base)
    loaded = set()
    for line in (ART / "stack.sha256").read_text().splitlines():
        pin, name = line.split()
        key = Path(name).name
        check(name in SOURCES and key not in pins, "unrecognized full design input")
        raw = (base / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == pin, "changed evidence for " + name)
        loaded.add(name)
        data[key], pins[key] = json.loads(raw), pin
    check(loaded == SOURCES, "missing full design record")
    return data, pins


def check_runs(data, pins):
    initial = data[state.INITIAL]
    arms = {i: data[key] for i, key in NAMES.items()}
    decoder.check_cells(arms, initial)
    h = data["factorial-hl.json"]
    f = data["factorial-full.json"]
    check(
        f["members"][:4] == [dict(m, bits=[0, *m["bits"]]) for m in h["members"]]
        and data["timing-full.json"]["records"][:4] == data["timing-hl.json"]["records"],
        "hierarchical subset changed",
    )
    for left, right in MATCHES:
        a, b = arms[left], arms[right]
        ref = a["recipe"]
        expected = dict(
            ref, id=NAMES[right][:-5], architecture=dict(ref["architecture"], hierarchy=False)
        )
        ini = initial["arms"][str(right)]
        other = initial["arms"][str(left)]
        match = initial["comparisons"][f"{left}_{right}"]
        check(
            b["recipe"] == expected
            and b["seed"] == 42
            and b["world"] == 8
            and b["status"] == "complete"
            and b["split"] == "development"
            and b["step"] == b["intervals"][-1]["last"] == 512
            and b["positions"] == 268435456
            and b["source"] == initial["source"]
            and b["teacher_params"] == 0
            and b["trainable"] == a["trainable"]
            and b["params"] == a["params"] == ini["unique_parameters"]
            and ini["fingerprint"] == other["fingerprint"]
            and ini["recipe"] == state.digest(expected)
            and match["identical"]
            and match["common"] == ini["tensors"] == other["tensors"]
            and match["first_unpaired"] == match["second_unpaired"] == match["changed"] == 0,
            "stack comparison changed the matched initialization or exposure",
        )
    members = decoder.check_factorial(data, pins, arms, full=(AXES, BITS, TERMS, PAIRS, NAMES))
    cost = decoder.check_costs(data, pins, arms, members, full=NAMES)
    return arms, cost, members


def scientific(x):
    mantissa, exponent = f"{x:.2e}".split("e")
    return mantissa + r"\times10^{" + str(int(exponent)) + "}"


def operators(summary):
    """Cross-check the counts, extrema and bitwise results quoted in the appendix."""
    plan = summary["plan"]
    records = summary["records"]
    derived = summary["derived"]
    flags = derived["checks"]
    check(
        summary["source_sha256"] == SAFETY_SOURCE
        and summary["stack"]["device"] == "H100"
        and summary["status"] == "complete"
        and plan["version"] == "long-probe-v1"
        and plan["world"] == 8
        and plan["measured"] == 5
        and plan["warmup"] == 2
        and plan["timings"] == "median-of-rank-max"
        and plan["synthetic"] is True
        and plan["max_width"] == 65536
        and plan["optimizer_updates"] == 0
        and not derived["training_authorized"]
        and not derived["full_model_performance_measured"]
        and not derived["failures"]
        and set(records) == set(flags)
        and len(flags) == 33,
        "incomplete synthetic safety evidence",
    )
    check(
        plan["correction"] == ["additive", "initial", "decay", "contrast", "adversarial"],
        "correction inventory",
    )
    for name in plan["correction"]:
        key = "correction-" + name
        row = records[key]["stats"]
        ok = (
            not row["sum_flagged"]
            and not row["sum_nonpositive_queries"]
            and not row["sum_exact_bank_diff"]
            and max(
                row["max_state_rel_l2"],
                row["max_mass_rel"],
                row["max_read_abs"],
                row["max_gradient_rel_l2"],
            )
            <= 1e-4
        )
        check(
            flags[key] == ok == (name not in ("adversarial", "contrast"))
            and row["sum_coordinates"] == 1024
            and derived["diagnostics"][key + "-positive-replay"]
            and max(
                row["max_replay_state_rel_l2"],
                row["max_replay_mass_rel"],
                row["max_replay_read_abs"],
            )
            <= 1e-4,
            "wrong correction result",
        )
    contrast = records["correction-contrast"]["stats"]
    adversary = records["correction-adversarial"]["stats"]
    check(
        contrast["sum_flagged"] == 0
        and min(contrast["max_state_rel_l2"], contrast["max_gradient_rel_l2"]) > 1e-4
        and adversary["sum_nonpositive_queries"] == 1280,
        "stress result changed",
    )
    times, savings = [], []
    sparse_failures = 0
    for case in plan["grid"]:
        prefix = "kv-" + case["name"] + "-"
        for variant in ("original", "grouped", "sparse"):
            key = prefix + variant
            rows = records[key]["intervals"]
            stat = records[key]["stats"]
            check(
                len(rows) == 5
                and stat["sum_forward_diff"]
                == stat["sum_invalid_reads"]
                == stat["sum_reference_forward_diff"]
                == 0
                and stat["max_reference_grad_rel_l2"] <= 0.05
                and flags[key] == (stat["sum_gradient_diff"] == 0),
                "archive parity mismatch",
            )
            if variant == "sparse":
                sparse_failures += int(not flags[key])
            else:
                check(flags[key], "original or grouped failed")
            wall = median(v["max_wall_ms"] for v in rows)
            used = max(v["max_extra_bytes"] for v in rows)
            if variant == "original":
                reference = wall, used
            elif variant == "grouped":
                ratio = derived["measurements"][key]
                check(
                    wall / reference[0] == ratio["wall_ratio_to_original"] > 1
                    and 0 < used / reference[1] == ratio["extra_bytes_ratio_to_original"] < 1,
                    "timing or allocation mismatch",
                )
                times.append(wall / reference[0])
                savings.append(100 * (1 - used / reference[1]))
    check(
        len(times) == 8 and sparse_failures == 6 and sum(flags.values()) == 25,
        "safety tally changed",
    )
    for prefix in ("prefix-", "dense-"):
        items = [k for k in flags if k.startswith(prefix)]
        check(
            len(items) == 2
            and all(flags[k] and records[k]["stats"]["max_future_abs"] == 0 for k in items),
            "missing prefix or dense check",
        )
        if prefix == "dense-":
            check(
                all(
                    records[k]["stats"]["sum_gradient_diff"] > 0
                    and records[k]["stats"]["sum_native_conflict"] == 8
                    for k in items
                ),
                "revisit dense constructor",
            )
    return state.interpolate(
        "safety",
        dict(
            CHECKS=len(flags),
            PASSED=sum(flags.values()),
            STATE=scientific(contrast["max_state_rel_l2"]),
            GRAD=scientific(contrast["max_gradient_rel_l2"]),
            COORDS=f"{contrast['sum_coordinates']:,}",
            QUERIES=f"{adversary['sum_nonpositive_queries']:,}",
            READ=scientific(adversary["max_read_abs"]),
            SHAPES=len(times),
            SPARSE=sparse_failures,
            MINTIME=f"{min(times):.2f}",
            MAXTIME=f"{max(times):.2f}",
            MINSAVE=f"{min(savings):.1f}",
            MAXSAVE=f"{max(savings):.1f}",
        ),
    )


def render(data, pins):
    arms, costs, members = check_runs(data, pins)
    dev = {i: state.endpoint(arms[i]) for i in BITS}
    final = data["factorial-full.json"]["steps"]["512"]
    long = final["long_nll"]
    benefit = final["context_benefit"]
    effect = "flat:ar:loop"
    increments = [(21, 17), (26, 25), (28, 27), (30, 29)]
    contrasts = [f"loop-{i}-{j}" for i, j in increments]
    slopes = []
    for (i, j), key in zip(increments, contrasts, strict=True):
        label = ("Flat " if BITS[i][0] else "H/L ") + ("AR" if BITS[i][1] else "masked")
        check(
            long[key]["estimate"] < 0 and (benefit[key]["estimate"] < 0) == bool(BITS[i][1]),
            "revisit decoder slope",
        )
        cols = [label] + [
            r"\(" + state.interval(final[k][key]) + r"\)"
            for k in ("short_nll", "long_nll", "context_benefit")
        ]
        slopes.append(" & ".join(cols) + r" \\")
    hl, flat = [
        long[j]["estimate"] - long[i]["estimate"]
        for i, j in ((contrasts[0], contrasts[1]), (contrasts[2], contrasts[3]))
    ]
    check(
        flat < 0 < hl
        and math.isclose(flat - hl, long[effect]["estimate"], abs_tol=1e-10)
        and benefit[effect]["ci95"][0] < 0 < benefit[effect]["ci95"][1]
        and benefit["ar:loop"]["ci95"][1] < 0,
        "interaction or uncertainty changed",
    )
    for h, f in MATCHES:
        check(
            dev[f]["causal"] < dev[h]["causal"] and state.exact(dev[f]) < state.exact(dev[h]),
            "recheck language and recovery directions",
        )
    main = state.interpolate(
        "stack",
        dict(
            FLATLOSS=state.interval(long["flat"], -1),
            FLATEXACT=state.interval(final["exact"]["flat"], -100, 2),
            FM=f"{-long[contrasts[2]]['estimate']:.4f}",
            FA=f"{-long[contrasts[3]]['estimate']:.4f}",
            THREE=state.interval(long[effect]),
        ),
    )
    flat_cells = {
        i: ("Flat " + ("AR" if BITS[i][1] else "masked"), decoder.CELLS[j][1]) for j, i in MATCHES
    }
    rows = decoder.render_rows(arms, costs, flat_cells)
    revisions = {
        i: round(v["linked"]["tasks"]["update"]["learned"]["exact"] * 128) for i, v in dev.items()
    }
    deficits = [revisions[h] - revisions[f] for h, f in MATCHES]
    extra = costs[27]["trainer_seconds"] - costs[17]["trainer_seconds"]
    wait = costs[27]["validation_and_sync_seconds"] - costs[17]["validation_and_sync_seconds"]
    steps = [str(members[i]["first_clock"]["step"]) for i in FLAT]
    penalty = dev[30]["causal"] - dev[30]["metrics"]["short"]["nll"]
    check(
        min(deficits) > 0
        and min(dev, key=lambda i: dev[i]["causal"]) == 30
        and penalty > 0
        and all(dev[i]["domains"]["english"]["net"] == 0 for i in (29, 30))
        and final["probe_net"]["flat"]["ci95"][0] < 0 < final["probe_net"]["flat"]["ci95"][1]
        and final["linked_nll"]["flat"]["estimate"] > 0
        and 0 < wait < extra,
        "recheck revisions, tradeoff or timing",
    )
    detail = state.interpolate(
        "stack_detail",
        dict(
            SLOPES="\n".join(slopes),
            FLATPAIR=f"{flat:.4f}",
            HLPAIR=f"{hl:.4f}",
            SHORT=state.interval(final["short_nll"][effect]),
            BENEFIT=state.interval(benefit[effect]),
            SLOPE=state.interval(benefit["ar:loop"]),
            PENALTY=f"{penalty:.4f}",
            REVFLAT=revisions[30],
            REVHL=revisions[26],
            MINREV=min(deficits),
            MAXREV=max(deficits),
            HITS=dev[17]["linked"]["overall"]["complete_hits"],
            LINKED=state.interval(final["linked_nll"]["flat"]),
            NET=state.interval(final["probe_net"]["flat"], 100, 1),
            FLATSTEPS=", ".join(steps[:-1]) + " and " + steps[-1],
            WAIT=f"{wait:.2f}",
            EXTRA=f"{extra:.2f}",
        ),
    )
    return {
        "stack.tex": main,
        "flat_rows.tex": "\n".join(rows) + "\n",
        "stack_detail.tex": detail,
        "safety.tex": operators(data["summary.json"]),
    }


def verify(base=BASE, path=ART):
    expected = render(*inputs(base))
    for name, text in expected.items():
        check(text == (path / name).read_text(), "stale stack results " + name)
    return "\n".join(expected.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    if args.render:
        for name, text in render(*inputs(args.base)).items():
            (ART / name).write_text(text)
    verify(args.base)
    print("Eight cells, 399 factorial estimates, 252 paired edges and 33 operator checks verified")
