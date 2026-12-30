"""Reconcile published S17 text comparisons without model or document access."""

import math
from .public import check, read, ROOT, TRAINING, metric, match, CELLS, EFFECTS, DRAWS, SEED

SOURCE = {
    "native": (
        "87a3e0fea7620916c8a7823ba52391c6e2e5bfd44ae593cb666b48e5b1aa8c82",
        "eed0a8f6ff8198cd3c8e3d350c183bd84d31417146a199c155b7bb87c08f0964",
    ),
    "protected": (
        "3c4d7c853a5c0ac31a61d8a9a92f835d2ce86f1d732f68d13b45ab3f9eac46fa",
        "cc2e3c9e3d0515c9524bc54f9d2fc9fb967376b426f58c639860c4a842c9dbc2",
    ),
}
PAIR = "d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0"
CAL = "078c7bd27569c42cbf065645c87f15d2411a3be6cc8b2fa9564de9386f139d46"
EARLIER = "b335667e5375508b7d390079750d090d4957f170fd3131351c6022e0f403c43b"
OLD = "f03789a778dae151bc02f3766841d1e794a78c8bf41e16068a32525010b49eea"
DOMAINS = ("english", "chinese", "math", "qa")
lengths = ("4096", "16384")


def point(x):
    lo, hi = x["interval95"]
    check(
        math.isfinite(lo) and math.isfinite(hi) and lo <= hi and math.isfinite(x["mean"]),
        "paired mean or interval",
    )
    return x["mean"]


def check_effect(a, b):
    match(point(a), b["estimate"])
    for x, y in zip(a["interval95"], b["ci95"], strict=True):
        match(x, y)


def verify(p):
    check(
        p["protocol"] == "s17-single-read-dev-v2"
        and p["device"] == "cpu"
        and p["split"] == "development"
        and p["family"] == "text"
        and p["exploratory"] is True
        and p["scheduled_training"] is False,
        "text scope",
    )
    check(
        p["cells"] == list(CELLS)
        and p["coefficients"] == EFFECTS
        and p["draws"] == DRAWS
        and p["bootstrap_seed"] == SEED
        and p["baseline"]
        == dict(document_context_pairs=512, neural_active_sums_equal=True, receipt=EARLIER)
        and set(p["runs"]) == set(SOURCE) == set(p["work"]),
        "text protocol",
    )
    data = p["results"]
    old = read(ROOT / "selector-text.json", OLD)["results"]
    historic = p["historical"]
    check(
        historic["sign"] == "protected shared minus separate augmented"
        and set(historic["lengths"]) == set(lengths),
        "reference sign",
    )
    for role, (source, receipt) in SOURCE.items():
        run = p["runs"][role]
        check(run["source_sha256"] == source and run["receipt"] == receipt, "text receipt")
        for n in lengths:
            w = p["work"][role][n]
            check(
                w["prepared_blocks"] == w["index_queries"] == 2048
                and w["key_pages"] == w["value_pages"] == 6144
                and w["copy_id_pages"] == 4096
                and w["pointer_extra_lookups"] == 0,
                "shared page budget",
            )
            if role == "native":
                check(
                    w["independent_inactive_documents"] == 8
                    and w["independent_inactive_tokens"] == 1792
                    and w["independent_mass_batches"] == 4
                    and 0 <= w["max_independent_sum_difference"] <= 1e-7,
                    "independent scores",
                )
    averages = {}
    for n in lengths:
        row = data[n]
        h = historic["lengths"][n]
        same = h["identical_pair_sequences"]
        check(
            row["documents"] == h["documents"] == 256
            and row["tokens"] == 65536
            and 0 <= same <= 256
            and 256 - same <= row["changed_companion"] <= 8 * (256 - same)
            and set(row["domains"]) == set(h["domains"]) == set(DOMAINS),
            "natural inventory",
        )
        idle = metric(row["inactive"])
        active = metric(row["active"])
        full = averages[n] = metric(row["full"])
        domains = {k: metric(row["domains"][k]) for k in DOMAINS}
        for i, key in enumerate(CELLS):
            match(idle[i], idle[i // 2 * 2])
            match(full[i], (7 * idle[i] + active[i]) / 8)
            match(full[i], sum(d[i] for d in domains.values()) / 4)
        for role, index in (("native", 0), ("protected", 2)):
            extra = data[role + "_copy_effects"][n]
            effect = ("copy_lexical", "copy_protected")[index // 2]
            check_effect(extra["equal_domain"], row["full"]["contrasts"][effect])
            for key in DOMAINS:
                x = extra["domains"][key]
                check(x["tokens"] == 16384 and x["blocks"] == 512, "domain denominator")
                check_effect(x["nll_change"], row["domains"][key]["contrasts"][effect])
                match(x["no_support_penalty"] + x["supported_change"], x["nll_change"]["mean"])
        # The old gate scores only 32 slots, with the original 224 inactive ones.
        match(point(h["delta"]), full[3] - full[0] - point(old[n]["equal_domain"]))
        for key, vals in domains.items():
            match(
                point(h["domains"][key]),
                vals[3] - vals[0] - point(old[n]["domains"][key]["nll_change"]),
            )
    shift = metric(data["short_minus_full"])
    for i in range(4):
        match(shift[i], averages["4096"][i] - averages["16384"][i])
    match(
        point(historic["short_minus_full"]),
        shift[3] - shift[0] + point(old["additional_change_16k_minus_4k"]),
    )
    return averages


def check_gate(p, calibration, training):
    means = verify(p)
    check(
        calibration["paired_sha256"] == PAIR
        and calibration["training_sha256"] == TRAINING
        and training["split"] == "training"
        and training["gate"] == calibration["gate"]
        and calibration["family"] == "text"
        and calibration["eligible_for_nomination"] is False
        and calibration["split"] == "development"
        and calibration["exploratory"] is True
        and calibration["draws"] == DRAWS
        and calibration["seed"] == SEED,
        "gate provenance",
    )
    return bounds(calibration["results"], means)


def bounds(results, means):
    check(set(results["lengths"]) == set(lengths), "missing length")
    baselines = {"minus_protected": 2, "minus_lexical": 0, "minus_always": 3}
    windows = {}
    for n in lengths:
        outcome = results["lengths"][n]
        check(
            outcome["documents"] == 256
            and outcome["tokens"] == 65536
            and outcome["blocks"] == 2048
            and 0 <= outcome["ambiguous_documents"] <= outcome["affected_documents"] <= 256
            and outcome["affected_documents"]
            <= outcome["active_blocks"]
            <= 8 * outcome["affected_documents"],
            "activation inventory",
        )
        check(
            0
            <= outcome["correct_top"]
            <= outcome["supported"]
            <= outcome["touched"]
            <= 4 * outcome["active_blocks"]
            and 0 <= outcome["wrong_top"] <= outcome["touched"] - outcome["correct_top"]
            and 0 <= outcome["miss_penalty"] <= outcome["ceiling"] + 1e-12,
            "top or support counters",
        )
        check(set(outcome["effects"]) == set(baselines) | {"full_nll"}, "choice of denominator")
        for key, v in outcome["effects"].items():
            check(set(v["domains"]) == set(DOMAINS), "domain roster")
            for side in ("lower", "upper"):
                match(
                    point(v["overall"][side]),
                    sum(point(d[side]) for d in v["domains"].values()) / 4,
                )
            for item in [v["overall"], *v["domains"].values()]:
                check(point(item["lower"]) <= point(item["upper"]) + 1e-10, "inconsistent bounds")
                if not outcome["ambiguous_documents"]:
                    match(point(item["lower"]), point(item["upper"]))
        limits = windows[n] = {
            key: tuple(point(v["overall"][side]) for side in ("lower", "upper"))
            for key, v in outcome["effects"].items()
        }
        for key, i in baselines.items():
            for end, total in zip(limits[key], limits["full_nll"], strict=True):
                match(end, total - means[n][i])
        check(
            limits["minus_protected"][1] <= outcome["ceiling"] + 1e-7
            and outcome["ceiling"] <= 4 * math.log(2) * outcome["active_blocks"] / 65536 + 1e-7,
            "upper copy penalty",
        )
        if not outcome["active_blocks"]:
            for end in limits["minus_protected"]:
                match(end, 0)
    for key in baselines.keys() | {"full_nll"}:
        effect = results["short_minus_full"][key]
        short, full = windows["4096"][key], windows["16384"][key]
        match(point(effect["lower"]), short[0] - full[1])
        match(point(effect["upper"]), short[1] - full[0])
    return windows


def load():
    return (
        read(ROOT / "shared-text.json", PAIR),
        read(ROOT / "copy-calibration-text.json", CAL),
        read(ROOT / "copy-calibration-training.json", TRAINING),
    )


if __name__ == "__main__":
    print("gated identification limits", check_gate(*load()))
