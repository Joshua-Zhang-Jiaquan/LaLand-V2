"""Reconstruct a public AR control comparison from the named screen reports."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


# Frozen request bytes from the recurrent and conventional screen registries.
REQUESTS = {
    29: ("s29-flat-ar-s42", "2080364dad57b7a905e9aeb020ae696fef58b549867da2dbd4f4040fb64ba1bc"),
    30: (
        "s30-flat-ar-loop-s42",
        "1d1cce302cef1a2b7ad54d20e1d08a24f71c6691c213e6a61023ec699779fa00",
    ),
    34: ("s34-dense-s42", "56c9dbb2c5f3eab866ecd5b65b8d0c0fbea0cdbab5241572e4d4b5246f789958"),
    35: ("s35-window-s42", "4f88ecd4a75fb83c9b4784ead4e60390c2f702096de385ae29827016c69ad997"),
    36: ("s36-linear-s42", "1589be759ca0deda14e9d2738025bb07f50195debe9ed1f30734c5912d517449"),
    37: ("s37-sparse-s42", "52030b76319e5a1130f3efba24ab5865250410669dc543b1194af3a7df2b6a5a"),
    38: ("s38-hybrid-s42", "ed0fd531501a2f1622c57faf23ac186a2968f6f5bb692904759b140adf0c81c3"),
}
ORIGIN = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"
RELEASE = "06ca946929110acb26b94843ac9e5b1354330afc3a11aab657c4ac9ad7559256"
TRAINERS = {
    "research": "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284",
    "controls": "1c52153591857888b0c87a7e86747c52c2a87a501678bf6bb96c92affdbec0f9",
}
PANEL = "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
BINDINGS = "1095113ea939dfaf1c5447d24951eaf89c2c5bc457091ba0a589aa7a8238ffcb"
FIELDS = {
    "long_nll": ("language", "long_nll"),
    "context_benefit": ("language", "change_in_context_benefit"),
    "linked_nll": ("linked", "learned_causal_nll"),
    "exact": ("linked", "learned_exact"),
    "probe_net": ("single_key", "net"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pairs(control):
    check(type(control) is int and 34 <= control <= 38, "unknown control")
    return [(30, control), (29, control)] + ([(control, 34)] if control != 34 else [])


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def member(slot, raw):
    name, pin = REQUESTS[slot]
    r = json.loads(raw)
    receipt, last = r["receipt"], r["intervals"][-1]
    config = dict(r["recipe"], steps=512)
    check(config.pop("stream") == {} and config.pop("teacher_sha256") is None, "training options")
    spec = dict(
        id=name,
        phase="screen",
        kind="train",
        config=config,
        minutes=120 if slot in (34, 35) else 75,
    )
    check(
        receipt["spec"] == pin == sha(encode(spec))
        and receipt["id"] == name
        and receipt["commit"] == ORIGIN
        and receipt["release"] == RELEASE
        and r["source"] == TRAINERS[config["model"]]
        and r["teacher_params"] == 0
        and r["status"] == "complete"
        and r["split"] == "development"
        and r["step"] == last["last"] == 512
        and r["positions"] == last["positions"] == 268435456
        and r["seed"] == 42
        and r["world"] == 8
        and re.fullmatch("[0-9a-f]{64}", r["checkpoint"])
        and type(r["params"]) is int
        and abs(r["params"] / 199635840 - 1) <= 0.02,
        "unmatched screen",
    )
    profile = r["profiles"][0]["profile"]
    rate, hours = profile["training_throughput"], receipt["scheduler_gpu_hours"]
    check(
        [profile[k] for k in ("first", "last", "warmup", "measured", "width")]
        == [21, 120, 20, 100, 16384]
        and all(finite(x) and x > 0 for x in (rate, hours)),
        "invalid cost",
    )
    dev = last["development"]
    link, metrics = dev["linked"], dev["metrics"]
    overall = link["overall"]
    for part in (dev, link):
        check(
            part["panel"] == PANEL
            and part["tokenizer"] == TOKENIZER
            and part["split"] == "development"
            and part["world"] == 8
            and part["decoder"] == "ar",
            "different panel",
        )
        if slot >= 34:
            check(
                part["family"] == config["architecture"]["family"]
                and part["routing_available"] is (slot >= 37),
                "control routing",
            )
    check(
        dev["protocol"] == "causal-prefix-v1"
        and dev["retrieve"] is True
        and dev["span"] == 16384
        and link["bindings"] == BINDINGS
        and link["protocol"] == "icml2027-development-linked-v1"
        and link["oracle"] is False
        and link.get("head_off", False) is False
        and [overall[k] for k in ("documents", "queries", "tokens")] == [32, 512, 1999],
        "unmatched panel",
    )
    net = 0
    for domain in ("english", "chinese"):
        row = dev["domains"][domain]
        check(
            all(type(row[k]) is int and 0 <= row[k] <= 20 for k in ("exact", "removed"))
            and row["net"] == row["exact"] - row["removed"],
            "invalid net count",
        )
        net += row["net"]
    short, long = metrics["short"]["nll"], metrics["long"]["nll"]
    linked, exact = (overall["learned"][k] for k in ("causal_nll", "exact"))
    check(
        all(finite(x) and x >= 0 for x in (short, long, linked, exact))
        and exact <= 1
        and exact * 512 == int(exact * 512)
        and long == dev["causal"]
        and math.isclose(short - long, metrics["short_minus_full_nll"], rel_tol=0, abs_tol=1e-9),
        "invalid scores",
    )
    return dict(
        arm=name,
        report=sha(raw),
        checkpoint=r["checkpoint"],
        params=r["params"],
        profile_positions_per_second=rate,
        scheduler_gpu_hours=hours,
        long_nll=long,
        context_benefit=short - long,
        linked_nll=linked,
        exact=exact,
        probe_net=net / 40,
    )


def base(control, reports):
    slots = sorted({slot for pair in pairs(control) for slot in pair})
    runs = {str(n): member(n, (reports / (REQUESTS[n][0] + ".json")).read_bytes()) for n in slots}
    check(len({x["checkpoint"] for x in runs.values()}) == len(slots), "duplicate checkpoint")
    return dict(
        version="ar-control-panel-v1",
        control=control,
        exploratory=True,
        split="development",
        seed=42,
        step=512,
        positions=268435456,
        anchor="17-lexical",
        decoder="ar",
        bootstrap=dict(
            draws=10000,
            unit="document",
            language_seed=77,
            linked_and_probe_seed=42,
            language_strata="domain",
            linked_strata="domain and task",
            single_key_strata="language",
        ),
        runs=runs,
    )


def costs(left, right):
    return dict(
        profile_rate_ratio=left["profile_positions_per_second"]
        / right["profile_positions_per_second"],
        scheduler_gpu_hours_delta=left["scheduler_gpu_hours"] - right["scheduler_gpu_hours"],
    )


def verify(raw, reports, sha256=None):
    digest = sha(raw)
    check(sha256 is None or digest == sha256, "changed aggregate")
    packet = json.loads(raw)
    control = packet["control"]
    expected = base(control, reports)
    rebuilt = {}
    for a, b in pairs(control):
        name = f"{a}-{b}"
        left, right = expected["runs"][str(a)], expected["runs"][str(b)]
        rebuilt[name] = costs(left, right)
        for metric in FIELDS:
            item = packet["contrasts"][name][metric]
            estimate, ci = item["estimate"], item["ci95"]
            limit = {"exact": 1, "probe_net": 2}.get(metric, math.inf)
            check(
                finite(estimate)
                and math.isclose(estimate, left[metric] - right[metric], rel_tol=0, abs_tol=1e-9)
                and type(ci) is list
                and len(ci) == 2
                and all(finite(x) for x in ci)
                and -limit <= ci[0] <= ci[1] <= limit,
                "invalid paired summary",
            )
            rebuilt[name][metric] = dict(estimate=estimate, ci95=ci)
    check(raw == encode(dict(expected, contrasts=rebuilt)), "different identities, costs or fields")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    print(verify(args.file.read_bytes(), args.reports, args.sha256))
