"""Reconcile public development reports. There is no scheduler or private-state reader."""

import json
import math

from clock_fit import reports
from crossing_review.observation import require, sha

# Canonical mapping from run identifier to published file SHA-256 at 0cd9cf0.
OBJECTIVE_FILES = "2e576f07d84b3b054745bf9e00216ae43927576b14fa52b2ab56f32c53281155"
FIRST_THIRTY = "df0ac6f6b5fda04e7e3b3842949a6c87e036e9dc127a0c5001d85922e7bc4280"
OBJECTIVES = "3f2a9c4f4d34c4005258dda1cf97f0c2f1def51294ede4a09e4ad36c2200872c"
ANCHOR = "0434d45be8aa7f8794a2a174a6f6bea23305d16d080dc3431549be71482a0a40"
LEGACY = "8ecdaac1fe03fc67e51a929888ce80db8e649a07b1942aaed2f6da9a7e79be20"
ORIGIN = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"
RELEASE = "06ca946929110acb26b94843ac9e5b1354330afc3a11aab657c4ac9ad7559256"
LATENT_ORIGIN = "ebdcad00e9cfa5adfda921433c6fbeea4f4de9b0331c2f70b8ae236fec4689d0"
LATENT_RELEASE = "03e632bba99bb0ea70c31db5d57fa6c1a504a58e439230359cb0aace443c3990"
TRAINERS = {
    "research": "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284",
    "controls": "1c52153591857888b0c87a7e86747c52c2a87a501678bf6bb96c92affdbec0f9",
}
PANEL = "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
BINDINGS = "1095113ea939dfaf1c5447d24951eaf89c2c5bc457091ba0a589aa7a8238ffcb"
DOMAINS = ("english", "chinese", "math", "qa")
LABELS = (
    "evidence pointer forget write gated add-unadjusted gated-unadjusted index recent linear "
    "lexical subtraction uncorrected resident local persistent latent latent-persistent "
    "hl-ar hl-ar-loop flat flat-loop flat-ar flat-ar-loop one four untied "
    "dense window linear sparse hybrid"
).split()
NAMES = tuple(f"s{i:02d}-{label}-s42" for i, label in enumerate(LABELS, 7))


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha(encode(value))


def identity(row, name, pin):
    receipt = row["receipt"]
    require(
        receipt["id"] == name
        and all(type(row[k]) is int for k in ("seed", "world", "step", "positions"))
        and row["seed"] == 42
        and row["world"] == 8
        and row["step"] == 512
        and row["positions"] == 268435456
        and row["split"] == "development"
        and reports.digest(row["checkpoint"])
        and type(receipt["attempts"]) is int
        and receipt["attempts"] >= 1
        and reports.positive(receipt["scheduler_gpu_hours"])
        and reports.positive(row["trainer_gpu_hours"]),
        "Invalid development endpoint",
    )
    return dict(
        report_sha256=pin,
        checkpoint=row["checkpoint"],
        spec=receipt["spec"],
        source=row["source"],
        release=receipt["release"],
        commit=receipt["commit"],
        attempts=receipt["attempts"],
        scheduled_hours=receipt["scheduler_gpu_hours"],
        exit_hours=row["trainer_gpu_hours"],
    )


def historical(public):
    root = public / "objective"
    decision, objectives = reports.load(root / "objectives.json")
    anchor, routing = reports.load(public / "screens/anchor.json")
    names = {f"obj-{k}-s42": v for k, v in decision["checkpoints"].items()}
    require(
        digest(decision) == OBJECTIVES
        and digest(anchor) == ANCHOR
        and anchor["anchor"] == "17-lexical"
        and len(names) == 6
        and {p.stem for p in root.glob("obj-*-s42.json")} == set(names),
        "Changed objective roster or route",
    )
    rows = {}
    for name, checkpoint in sorted(names.items()):
        row, pin = reports.load(root / (name + ".json"))
        entry = identity(row, name, pin)
        require(
            entry["release"] == LEGACY and entry["checkpoint"] == checkpoint,
            "Legacy checkpoint mismatch",
        )
        rows[name] = entry
    require(
        digest({k: v["report_sha256"] for k, v in rows.items()}) == OBJECTIVE_FILES,
        "Changed objective reports",
    )
    return dict(objectives=objectives, anchor=routing, reports=rows)


def recipe_check(row, number):
    recipe, receipt = row["recipe"], row["receipt"]
    name = NAMES[number - 7]
    latent = number in (23, 24)
    owner = "controls" if number >= 34 else "research"
    require(
        recipe["id"] == receipt["id"] == name
        and recipe["model"] == owner
        and row["source"] == TRAINERS[owner]
        and receipt["commit"] == (LATENT_ORIGIN if latent else ORIGIN)
        and receipt["release"] == (LATENT_RELEASE if latent else RELEASE)
        and recipe["stream"] == {}
        and bool(recipe["teacher_sha256"]) == latent
        and type(row["trainable"]) is type(row["params"]) is int
        and 0 < row["trainable"] <= row["params"]
        and abs(row["params"] / 199635840 - 1) <= 0.02,
        "Unexpected trainer, topology or release",
    )
    # The first 30 exact recipes are committed by FIRST_THIRTY. Independently
    # reconstruct the final two from campaign.matrix before reports arrive.
    if number in (37, 38):
        expected = dict(
            id=name,
            seed=42,
            model="controls",
            architecture=dict(family=LABELS[number - 7], decoder="ar", size="200m"),
            answer_norm=True,
            answer_weight=0.05,
            router_norm=True,
            router_weight=0.0,
            state_weight=0.0,
            policy=[10 if number == 37 else 8, 1024, 65],
            pin_steps=[128, 512],
            pin_hours=[1.0],
            stream={},
            teacher_sha256=None,
        )
        require(encode(recipe) == encode(expected), "Changed final control recipe")
    config = dict(recipe, steps=512)
    del config["stream"]
    spec = dict(
        id=name,
        config=config,
        kind="train",
        phase="screen",
        minutes=120 if number in (34, 35) else 75,
    )
    if latent:
        spec["teacher"] = "results/obj-a1r1-s42/step-000128.pt"
    else:
        del config["teacher_sha256"]
    payload = (json.dumps(spec, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    require(sha(payload) == receipt["spec"], "Recipe and submitted specification disagree")


def qualification(row):
    (profile,) = row["profiles"]
    replay, p, cost = (profile[k] for k in ("replay", "profile", "cost"))
    arch = row["recipe"]["architecture"]
    fraction = p["peak_board_fraction"]
    require(
        reports.positive(fraction)
        and fraction < 1
        and replay["step"] == 2
        and reports.digest(replay["execution_sha256"])
        and len(replay["checks"]) == 8
        and all(
            type(c["values"]) is int
            and c["values"] > 0
            and type(c["max_abs"]) in (int, float)
            and 0 <= c["max_abs"] < math.inf
            for c in replay["checks"]
        ),
        "Incomplete hardware replay",
    )
    mass = cost.get("mass_audit")
    if row["recipe"]["id"] == "s16-linear-s42":
        require("mass_audit" not in cost, "S16 executes no subtraction")
    elif row["recipe"]["model"] == "research" and arch["correction"] in ("subtract", "surviving"):
        require(mass is not None, "Missing subtraction audit")
    if mass is not None:
        require(
            set(mass) == {"coordinates", "nonpositive", "nonfinite", "flagged"}
            and type(mass["coordinates"]) is int
            and mass["coordinates"] > 0
            and all(
                type(mass[k]) is int and 0 <= mass[k] <= mass["coordinates"]
                for k in ("nonpositive", "nonfinite", "flagged")
            ),
            "Invalid subtraction counts",
        )
    passed = fraction < 0.968 and (mass is None or mass["nonfinite"] == mass["flagged"] == 0)
    return dict(
        qualified=passed,
        peak_board_fraction=fraction,
        profile=digest({k: profile[k] for k in ("profile", "replay", "cost")}),
        replay_sha256=replay["execution_sha256"],
        mass_audit=mass,
        rate=p["training_throughput"],
    )


def scores(row):
    arch = row["recipe"]["architecture"]
    dev = row["intervals"][-1]["development"]
    link = dev["linked"]
    require(
        {128, 256, 384, 512} <= {i["last"] for i in row["intervals"]}
        and dev["protocol"] == "causal-prefix-v1"
        and dev["span"] == 16384
        and dev.get("family") == arch.get("family")
        and dev["retrieve"] is True
        and set(dev["domains"]) == set(DOMAINS)
        and link["protocol"] == "icml2027-development-linked-v1"
        and link["bindings"] == BINDINGS
        and link["oracle"] is False
        and link["overall"]["queries"] == 512
        and link["overall"]["tokens"] == 1999
        and all(
            part["panel"] == PANEL
            and part["tokenizer"] == TOKENIZER
            and part["world"] == 8
            and part["split"] == "development"
            and part["decoder"] == arch["decoder"]
            and not part.get("head_off")
            and not part.get("oracle")
            for part in (dev, link)
        ),
        "Changed scoring mode or panel",
    )
    domains, net = {}, {}
    for name in DOMAINS:
        stats = dev["domains"][name]
        domains[name] = stats["long"]["nll"]
        require(
            reports.positive(domains[name])
            and reports.positive(stats["short"]["nll"])
            and not any(k.startswith("head_off") for k in stats["long"]),
            "Invalid deployed loss",
        )
        if name in DOMAINS[:2]:
            require(
                all(type(stats[k]) is int and 0 <= stats[k] <= 20 for k in ("exact", "removed"))
                and type(stats["net"]) is int
                and stats["net"] == stats["exact"] - stats["removed"],
                "Invalid net single-key counts",
            )
            net[name] = stats["net"]
    nll = sum(domains.values()) / 4
    linked = link["overall"]["learned"]["causal_nll"]
    require(
        reports.positive(linked)
        and math.isclose(nll, dev["causal"], rel_tol=1e-10)
        and dev["causal"] == dev["metrics"]["long"]["nll"],
        "Inconsistent equal-domain loss",
    )
    return dict(nll=nll, by_domain=domains, linked_nll=linked, net=net, net_count=sum(net.values()))


def components(folder, anchors):
    seen = {p.stem for p in folder.glob("s??-*-s42.json")}
    require(
        set(NAMES[:30]) <= seen <= set(NAMES) and set(anchors) <= seen, "Unexpected screen roster"
    )
    items, timing = {}, {}
    for number, name in enumerate(NAMES, 7):
        if name not in seen:
            continue
        row, pin = reports.load(folder / (name + ".json"))
        # Reuse audited public checks for interval continuity, profile geometry,
        # throughput, one-hour alarm and teacher/clock/report linkage.
        label, data = reports.screen(folder, number, anchors)
        require(label == name and data["report_sha256"] == pin, "Inconsistent screen bytes")
        recipe_check(row, number)
        arch = row["recipe"]["architecture"]
        items[name] = dict(
            **identity(row, name, pin),
            **qualification(row),
            **scores(row),
            rounds=arch.get("rounds", 1),
            decoder=arch["decoder"],
            recipe=digest(row["recipe"]),
            prep=data["teacher_hours"],
        )
        timing[name] = data
    require(
        digest({k: items[k]["report_sha256"] for k in NAMES[:30]}) == FIRST_THIRTY,
        "Changed reviewed screen reports",
    )
    return items, timing
