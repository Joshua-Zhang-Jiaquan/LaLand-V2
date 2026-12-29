"""Check paired H/L decoder and prefix results using public aggregates only."""

import argparse
import hashlib
import json
import math

import state_records as state
from screen_records import ART, BASE, check

CELLS = {17: ("Masked", 0), 21: ("Masked", 2), 25: ("AR", 0), 26: ("AR", 2)}
PREFIX = {17: "No cell", 21: "Local", 22: "Persistent", 23: "Local latent", 24: "Persistent latent"}
ARMS = {**state.ARMS, 25: "s25-hl-ar-s42.json", 26: "s26-hl-ar-loop-s42.json"}
EDGES = {(21, 17): "loop", (26, 25): "loop", (25, 17): "ar", (26, 21): "ar"}
SOURCES = {
    ARMS[25],
    ARMS[26],
    "trajectory-25-17.json",
    "trajectory-26-21.json",
    "trajectory-26-25.json",
    "factorial-hl.json",
    "timing-hl.json",
    "state-clocks.json",
    "prefix-order.json",
}
TERMS = {
    "ar": [-0.5, -0.5, 0.5, 0.5],
    "loop": [-0.5, 0.5, -0.5, 0.5],
    "ar:loop": [1, -1, -1, 1],
    **{
        f"{name}-{i}-{j}": [int(k == i) - int(k == j) for k in CELLS]
        for (i, j), name in EDGES.items()
    },
}
FIELDS = {
    "long_nll": ("language", "long_nll"),
    "short_nll": ("language", "short_nll"),
    "context_benefit": ("language", "change_in_context_benefit"),
    "exact": ("linked", "learned_exact"),
    "linked_nll": ("linked", "learned_causal_nll"),
    "probe_net": ("single_key", "net"),
}


def inputs(base=BASE):
    data, pins = state.inputs(base)
    extra = set()
    for line in (ART / "decoder.sha256").read_text().splitlines():
        pin, name = line.split()
        check(name in SOURCES and name not in pins, "unrecognized decoder evidence")
        raw = (base / "screens" / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == pin, "changed evidence for " + name)
        extra.add(name)
        data[name], pins[name] = json.loads(raw), pin
    check(extra == SOURCES, "missing decoder evidence")
    return data, pins


def check_cells(arms, initial):
    state.validate_arms({i: arms[i] for i in state.ARMS}, initial)
    check(len({r["checkpoint"] for r in arms.values()}) == len(arms), "duplicate checkpoint")
    for masked, ar in ((17, 25), (21, 26)):
        old, run = arms[masked], arms[ar]
        cfg = old["recipe"]
        arch = dict(cfg["architecture"], decoder="ar")
        init, ref = [initial["arms"][str(i)] for i in (ar, masked)]
        comp = initial["comparisons"][f"{masked}_{ar}"]
        check(
            run["recipe"] == dict(cfg, id=ARMS[ar][:-5], architecture=arch)
            and run["status"] == "complete"
            and run["params"] == old["params"] == init["unique_parameters"]
            and run["trainable"] == old["trainable"] - 2560
            and run["teacher_params"] == 0
            and run["step"] == run["intervals"][-1]["last"] == 512
            and run["source"] == initial["source"]
            and run["seed"] == 42
            and run["world"] == 8
            and run["split"] == "development"
            and run["positions"] == 268435456
            and init["recipe"] == state.digest(run["recipe"])
            and init["fingerprint"] == ref["fingerprint"]
            and comp["common"] == init["tensors"] == ref["tensors"]
            and comp["identical"]
            and comp["changed"] == 0
            and comp["first_unpaired"] == comp["second_unpaired"] == 0,
            "decoder comparison has unmatched recipes, exposure or initial weights",
        )


def metrics(run, step):
    (window,) = (w for w in run["intervals"] if w["last"] == step)
    dev = window["development"]
    check(
        window["positions"] == 524288 * step
        and dev["split"] == "development"
        and dev["decoder"] == run["recipe"]["architecture"]["decoder"]
        and dev["world"] == 8
        and dev["span"] == 16384,
        "unmatched language evaluation",
    )
    long = dev["metrics"]["long"]["nll"]
    short = dev["metrics"]["short"]["nll"]
    check(dev["causal"] == long, "causal metric")
    return dev, dict(long_nll=long, short_nll=short, context_benefit=short - long)


def answers(dev, ref):
    linked = dev["linked"]
    count = linked["overall"]
    check(
        dev["retrieve"]
        and linked["bindings"] == ref["linked"]["bindings"]
        and linked["panel"] == dev["panel"]
        and linked["tokenizer"] == dev["tokenizer"]
        and linked["decoder"] == dev["decoder"]
        and linked["split"] == "development"
        and not linked["oracle"]
        and not linked["head_off"]
        and count["queries"] == 512
        and count["tokens"] == 1999
        and count["documents"] == 32
        and count["complete_hits"] == 359
        and set(linked["tasks"]) == {"span", "update", "related", "math"}
        and all(t["queries"] == 128 for t in linked["tasks"].values())
        and sum(t["learned"]["exact"] * 128 for t in linked["tasks"].values())
        == count["learned"]["exact"] * 512
        == state.exact(dev)
        and all(
            dev["domains"][d]["exact"] - dev["domains"][d]["removed"] == dev["domains"][d]["net"]
            for d in state.LANG
        ),
        "unmatched answers",
    )
    return dict(
        exact=count["learned"]["exact"],
        linked_nll=count["learned"]["causal_nll"],
        probe_net=sum(dev["domains"][d]["net"] for d in state.LANG) / 40,
    )


def check_factorial(data, pins, arms, *, full=None):
    """Recompute all point estimates directly from arm means and compare simple CIs."""
    if full is None:
        cells = {i: [int(d == "AR"), int(j == 2)] for i, (d, j) in CELLS.items()}
        axes, terms, pairs, names = ["ar", "loop"], TERMS, EDGES, ARMS
        f = data["factorial-hl.json"]
    else:
        axes, cells, terms, pairs, names = full
        f = data["factorial-full.json"]
    check(
        f["version"] == "screen-factorial-v1"
        and f["axes"] == axes
        and f["split"] == "development"
        and f["seed"] == 42
        and f["exploratory"] is True
        and f["resamples"] == 10000
        and f["coefficients"] == terms
        and set(f["steps"]) == {*state.STEPS, "alarm"}
        and [m["slot"] for m in f["members"]] == list(cells),
        "unexpected factorial design",
    )
    members = {m["slot"]: m for m in f["members"]}
    ref = state.endpoint(arms[17])
    for i, m in members.items():
        check(
            m["checkpoint"] == arms[i]["checkpoint"]
            and m["report"] == pins[names[i]]
            and m["bits"] == cells[i]
            and 1.02
            < m["first_clock"]["hours"]
            < m["endpoint_hours"]
            < arms[i]["trainer_gpu_hours"],
            "unmatched factorial member or alarm",
        )
    for step, stats in f["steps"].items():
        values = {}
        for i, m in members.items():
            q = m["first_clock"]["step"] if step == "alarm" else int(step)
            dev, values[i] = metrics(arms[i], q)
            check(
                dev["panel"] == ref["panel"] and dev["tokenizer"] == ref["tokenizer"],
                "inconsistent development panel",
            )
            if step in ("512", "alarm"):
                values[i].update(answers(dev, ref))
            if step == "512":
                check(
                    all(
                        dev["linked"]["tasks"][k]["learned"]["exact"] == 0
                        for k in ("related", "math")
                    ),
                    "revisit linked categories",
                )
        check(set(stats) == set(values[17]), "missing factorial metric")
        for metric, points in stats.items():
            check(set(points) == set(terms), "missing factorial contrast")
            for label, weights in terms.items():
                value = sum(w * values[i][metric] for i, w in zip(cells, weights, strict=True))
                state.check_estimate(points[label], value)
        for (i, j), name in pairs.items():
            curve = data[f"trajectory-{i}-{j}.json"]
            alarm = curve["first_clock"]
            check(
                curve["split"] == "development"
                and curve["seed"] == 42
                and curve["draws"] == 10000
                and alarm["threshold_hours"] == 1,
                "unpaired trajectory",
            )
            for side, k in (("first", i), ("second", j)):
                check(
                    curve[side + "_report"] == pins[names[k]]
                    and all(
                        alarm[side][v] == members[k]["first_clock"][v] for v in ("step", "hours")
                    ),
                    "trajectory source or clock mismatch",
                )
            edges = (
                alarm["effects"]
                if step == "alarm"
                else (
                    curve["endpoint"]
                    if step == "512"
                    else {"language": curve["common"][step]["first_minus_second"]}
                )
            )
            for metric, points in stats.items():
                group, key = FIELDS[metric]
                p = points[f"{name}-{i}-{j}"]
                raw = edges[group][key]
                check(
                    all(
                        math.isclose(x, y, abs_tol=1e-9)
                        for x, y in zip(
                            [p["estimate"], *p["ci95"]],
                            [raw["estimate"], *raw["ci95"]],
                            strict=True,
                        )
                    ),
                    "simple contrast or interval changed",
                )
    return members


def check_costs(data, pins, arms, members, *, full=None):
    names = ARMS if full is None else full
    logs = data["timing-hl.json" if full is None else "timing-full.json"]
    prices = data["state-clocks.json"]
    check(
        logs["version"] == "development-clock-v1"
        and logs["development_only"]
        and not logs["includes_teacher_preparation"]
        and logs["seed"] == prices["seed"] == 42
        and logs["world"] == prices["world"] == 8
        and prices["unit"] == "H100-hours"
        and prices["split"] == "development"
        and prices["step"] == 512
        and prices["measured_same_positions"]
        and not prices["matched_cost"]
        and prices["positions"] == 268435456,
        "wrong clock convention",
    )
    costs = {}
    for i, x in zip(members, logs["records"], strict=True):
        r = arms[i]
        profile = r["profiles"][0]["profile"]
        eval_s = sum(w["seconds"] for w in x["validation_windows"])
        seconds = sum(
            x[k]
            for k in (
                "cold_replay_seconds",
                "training_seconds_after_replay",
                "validation_and_sync_seconds",
                "other_update_residual_seconds",
                "post_replay_checkpoint_seconds",
                "final_exit_seconds",
            )
        )
        check(
            x["arm"] == r["recipe"]["id"]
            and x["report"] == pins[names[i]]
            and profile["width"] == 16384
            and profile["measured"] == 100
            and profile["warmup"] == 20
            and state.speed(r) == x["steady_positions_per_second"]
            and x["trainer_gpu_hours"] == r["trainer_gpu_hours"]
            and x["scheduler_gpu_hours"] == r["receipt"]["scheduler_gpu_hours"]
            and x["scheduler_gpu_hours"] >= x["trainer_gpu_hours"]
            and math.isclose(x["trainer_seconds"], seconds)
            and math.isclose(seconds * 8 / 3600, x["trainer_gpu_hours"])
            and math.isclose(x["validation_and_sync_seconds"], eval_s)
            and [(w["step"], w["answers"]) for w in x["validation_windows"]]
            == [(w["last"], w["development"]["retrieve"]) for w in r["intervals"]],
            "training and validation clock mismatch",
        )
        costs[i] = x
    for i in (17, 21, 31):
        r = arms[i]
        x = prices["arms"][r["recipe"]["id"]]
        check(
            x["report_sha256"] == pins[names[i]]
            and x["checkpoint"] == r["checkpoint"]
            and x["through_exit"] == x["trainer_exit"] == r["trainer_gpu_hours"]
            and x["scheduler"] == r["receipt"]["scheduler_gpu_hours"]
            and x["post_update"]
            == x["comparison_price"]
            < x["saved"]
            <= x["trainer_exit"]
            <= x["scheduler"]
            and (i == 31 or x["post_update"] == members[i]["endpoint_hours"]),
            "depth prices",
        )
    check(
        all(
            costs[i]["validation_and_sync_seconds"] > costs[j]["validation_and_sync_seconds"]
            and state.speed(arms[i]) > state.speed(arms[j])
            for i, j in ((17, 25), (21, 26))
        ),
        "revisit clock comparison",
    )
    return costs


def summary(group, domains, n):
    check(
        set(group["domains"]) == set(domains)
        and group["overall"]["documents"] == n * len(domains)
        and all(g["documents"] == n for g in group["domains"].values()),
        "panel denominator",
    )
    metrics = group["overall"]["metrics"]
    for key, stat in metrics.items():
        if key.endswith(("_nll", "_exact")):
            mean = sum(g["metrics"][key]["estimate"] for g in group["domains"].values()) / len(
                domains
            )
            state.check_estimate(stat, mean)
    return metrics


def check_prefix(packet, arms):
    check(
        packet["version"] == "context-dev-16k-v1"
        and packet["split"] == "development"
        and packet["diagnostic_only"]
        and packet["hardware"]["world"] == 8
        and "H100" in packet["hardware"]["device"]
        and packet["hardware"]["precision"] == "bf16"
        and math.isclose(packet["observed_seconds"] * 8 / 3600, packet["observed_h100_hours"]),
        "wrong prefix replay",
    )
    first = packet["entries"][0]["results"]
    results = {}
    for i, entry in zip(PREFIX, packet["entries"], strict=True):
        r, ident, z = arms[i], entry["identity"], entry["results"]
        ref = state.endpoint(r)
        check(
            ident["arm"] == r["recipe"]["id"]
            and ident["recipe"] == state.digest(r["recipe"])
            and ident["sha256"] == z["checkpoint"] == r["checkpoint"]
            and ident["source"] == r["source"]
            and ident["release"] == r["receipt"]["release"]
            and ident["step"] == 512
            and ident["seed"] == 42
            and ident["positions"] == r["positions"]
            and ident["config"] == z["model"]["config"]
            and z["model"]["decoder"] == "diffusion"
            and z["version"] == packet["version"]
            and z["split"] == "development"
            and z["world"] == 8
            and z["extrapolate"] is False
            and z["bootstrap_seed"] == 2027
            and z["draws"] == 10000
            and z["panel_records"] == first["panel_records"]
            and z["panel"] == ref["panel"]
            and z["tokenizer"] == ref["tokenizer"],
            "unmatched native prefix replay",
        )
        base = z["native"]["natural"]
        nat = summary(base, state.DOMAINS, 64)
        for q, key in (("short", "short"), ("full", "long")):
            state.check_estimate(nat[q + "_nll"], ref["metrics"][key]["nll"])
            for d, vals in base["domains"].items():
                state.check_estimate(vals["metrics"][q + "_nll"], ref["domains"][d][key]["nll"])
        for q in ("short", "shuffled"):
            state.check_estimate(
                nat[q + "_minus_full_nll"],
                nat[q + "_nll"]["estimate"] - nat["full_nll"]["estimate"],
            )
        short, shuffle = nat["short_minus_full_nll"], nat["shuffled_minus_full_nll"]
        check(
            short["estimate"] < 0 and shuffle["ci95"][0] <= 0 <= shuffle["ci95"][1],
            "revisit natural context conclusions",
        )
        tests = z["native"]["controlled"]
        summary(tests["all"], state.LANG, 20)
        for d, vals in tests["all"]["domains"].items():
            state.check_estimate(vals["metrics"]["net_exact"], ref["domains"][d]["net"] / 20)
        answer = summary(tests["remote"], state.LANG, 16)
        net, loss = answer["net_exact"], answer["removed_minus_intact_answer_nll"]
        state.check_estimate(
            net, answer["intact_exact"]["estimate"] - answer["removed_exact"]["estimate"]
        )
        state.check_estimate(
            loss, answer["removed_answer_nll"]["estimate"] - answer["intact_answer_nll"]["estimate"]
        )
        count = net["estimate"] * 32
        check(
            count.is_integer() and 0 < count <= 32 and loss["ci95"][0] > 0,
            "revisit distant binding conclusions",
        )
        results[i] = short, shuffle, net, loss
    return results


def render_rows(arms, costs, cells):
    table = []
    for i, (decoder, updates) in cells.items():
        d, cost = state.endpoint(arms[i]), costs[i]
        net = "/".join(str(d["domains"][lang]["net"]) for lang in state.LANG)
        table.append(
            f"{decoder} & {updates} & {d['metrics']['short']['nll']:.4f} & {d['causal']:.4f} & "
            f"{state.exact(d)} & {net} & {state.speed(arms[i]):,.0f} & "
            f"{cost['validation_and_sync_seconds']:.2f} & {cost['trainer_gpu_hours']:.4f} & "
            f"{cost['scheduler_gpu_hours']:.4f} " + r"\\"
        )
    return table


def render(data, pins):
    arms = {k: data[name] for k, name in ARMS.items()}
    initial = data[state.INITIAL]
    check_cells(arms, initial)
    members = check_factorial(data, pins, arms)
    costs = check_costs(data, pins, arms, members)
    order = check_prefix(data["prefix-order.json"], arms)
    stats = data["factorial-hl.json"]["steps"]
    last = stats["512"]
    alarm = stats["alarm"]["exact"]["ar:loop"]
    long = last["long_nll"]
    exact = last["exact"]
    check(
        long["loop-21-17"]["estimate"] < long["loop-26-25"]["estimate"] < 0
        and exact["loop-21-17"]["estimate"] > 0 > exact["loop-26-25"]["estimate"]
        and alarm["estimate"] > 0 > exact["ar:loop"]["estimate"],
        "revisit factorial directions",
    )
    price = data["state-clocks.json"]["arms"]
    one, two = [price[arms[i]["recipe"]["id"]] for i in (31, 21)]
    dev = {i: state.endpoint(arms[i]) for i in CELLS}
    main = state.interpolate(
        "decoder",
        dict(
            MASKRED=f"{-long['loop-21-17']['estimate']:.4f}",
            ARRED=f"{-long['loop-26-25']['estimate']:.4f}",
            LOSSINT=state.interval(long["ar:loop"]),
            MASKZERO=state.exact(dev[17]),
            MASKTWO=state.exact(dev[21]),
            ARZERO=state.exact(dev[25]),
            ARTWO=state.exact(dev[26]),
            EXACTINT=state.interval(exact["ar:loop"], 512, 0),
        ),
    )
    table = render_rows(
        arms,
        costs,
        {i: ("H/L " + ("masked" if d == "Masked" else d), j) for i, (d, j) in CELLS.items()},
    )
    order_rows = []
    for i, (short, shuffle, net, loss) in order.items():
        cells = [
            PREFIX[i],
            r"\(" + state.interval(short, n=5) + r"\)",
            r"\(" + state.interval(shuffle, n=5).replace("-0.00000", "0.00000") + r"\)",
            r"\(" + state.interval(net, 32, 0) + r"\)",
            r"\(" + state.interval(loss, n=2) + r"\)",
        ]
        order_rows.append(" & ".join(cells) + r" \\")
    steps = [str(m["first_clock"]["step"]) for m in members.values()]
    detail = state.interpolate(
        "decoder_detail",
        dict(
            ROWS="\n".join(table),
            ORDERROWS="\n".join(order_rows),
            COMPLETE=dev[17]["linked"]["overall"]["complete_hits"],
            WITHOUT=initial["comparisons"]["17_25"]["common"],
            WITH=initial["comparisons"]["21_26"]["common"],
            FROZEN=f"{arms[17]['trainable'] - arms[25]['trainable']:,}",
            ADDED=f"{arms[21]['params'] - arms[17]['params']:,}",
            CHANGED=initial["comparisons"]["17_21"]["changed"],
            ARBASE=state.interval(long["ar-25-17"]),
            ARLOOP=state.interval(long["ar-26-21"]),
            CONTEXT=state.interval(last["context_benefit"]["ar:loop"]),
            PROBE=state.interval(last["probe_net"]["ar:loop"], 100, 1),
            AVERAGE=state.interval(exact["loop"], 100, 2),
            ALARM=state.interval(alarm, 100, 2),
            STEPS=", ".join(steps[:-1]) + " and " + steps[-1],
            ONEPRICE=f"{one['post_update']:.4f}",
            TWOPRICE=f"{two['post_update']:.4f}",
            ONEBILL=f"{one['scheduler']:.4f}",
            TWOBILL=f"{two['scheduler']:.4f}",
            REPLAY=f"{data['prefix-order.json']['observed_h100_hours']:.4f}",
        ),
    )
    return {"decoder.tex": main, "decoder_detail.tex": detail}


def verify(base=BASE, path=ART):
    expected = render(*inputs(base))
    for name, text in expected.items():
        check(text == (path / name).read_text(), "stale decoder results " + name)
    return "\n".join(expected.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        for name, text in render(*inputs()).items():
            (ART / name).write_text(text)
    verify()
    print(f"{len(CELLS)} H/L cells and {len(PREFIX)} native prefix interventions verified")
