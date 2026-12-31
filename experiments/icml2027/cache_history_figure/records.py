"""Reconcile paired training contrasts from one pinned aggregate."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "suffix_history/f2-f1-8954.json"
PIN = "9674c4431876f9ecf7a23c2b0fa72a079a522abf778d08561ee295fb7b704a6b"
PAIRS = {"en": 16, "zh": 7, "math": 16, "qa": 16}
EFFECTS = {
    "posterior_length": ("posterior_16", "posterior_65"),
    "posterior_swap": ("posterior_donor", "posterior_65"),
    "over_fixed": ("fixed_65", "posterior_65"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    check(math.isclose(x, y, abs_tol=1e-12, rel_tol=0), "Paired arithmetic mismatch")


def pinned(raw):
    check(hashlib.sha256(raw).hexdigest() == PIN, "Unexpected aggregate digest")
    return json.loads(raw)


def load():
    return pinned(SOURCE.read_bytes())


def verify_arm(data, name):
    views = data["scores"][name]
    all_slots = views["all"]
    for key in (*EFFECTS, "posterior_gain", "fixed_length", "extra"):
        cell = all_slots[key]
        domains = cell["by_domain"]
        lo, hi = cell["ci95"]
        check(
            math.isfinite(lo) and lo < cell["mean"] < hi and math.isfinite(hi), "Invalid interval"
        )
        check(domains.keys() == PAIRS.keys(), "Unexpected domain roster")
        close(cell["mean"], sum(domains[d] * n for d, n in PAIRS.items()) / 55)
    for domain in (None, *PAIRS):

        def at(key, slot="all"):
            x = views[slot][key]
            return x["mean"] if domain is None else x["by_domain"][domain]

        for key, (left, right) in EFFECTS.items():
            close(at(key), at(left) - at(right))
            close(at(key), (at(key, "first") + 31 * at(key, "later")) / 32)
        close(at("posterior_length"), at("older_correct") + at("remaining"))
        close(at("posterior_gain"), at("base") - at("posterior_65"))
        close(at("fixed_length"), at("fixed_16") - at("fixed_65"))
        close(at("extra"), at("posterior_length") - at("fixed_length"))
    s = data["sensitivity"][name]
    mean = all_slots["posterior_length"]["mean"]
    close(s["mean"], mean)
    check(s["positives"] + s["negatives"] + s["ties"] == 55, "Unpaired sample")
    for domain, n in PAIRS.items():
        value = all_slots["posterior_length"]["by_domain"][domain]
        close(s["omit_domain"][domain], (55 * mean - n * value) / (55 - n))
    check(
        all(
            all_slots[k]["ci95"][0] > 0
            for k in ("posterior_length", "posterior_gain", "posterior_swap", "extra")
        )
        and all_slots["over_fixed"]["ci95"][0] < 0 < all_slots["over_fixed"]["ci95"][1]
        and data["gates"][name] == dict(length=True, older=True, iteration=False),
        "Figure caption disagrees with gate or interval",
    )


def records(data):
    binding = data["binding"]
    expected = dict(
        split="training diagnostic",
        eligible_for_selection=False,
        step=8954,
        shape=[110, 65536],
        targets=28160,
        pairs=55,
        draws=10000,
        seed=42,
        endpoint="F2_native16.posterior_length",
    )
    for k, v in expected.items():
        check(type(binding[k]) is type(v) and binding[k] == v, f"Unexpected {k}")
    audit = data["audit"]
    check(
        (
            audit["history_count"],
            audit["paths"],
            audit["correct_older"],
            audit["strict_age_correct"],
        )
        == (440, 1760, 1397, 1394),
        "Changed coverage",
    )
    rows = []
    for panel, base in (("A", "native16"), ("B", "cued65")):
        for arm in ("F2", "F1"):
            verify_arm(data, arm + "_" + base)
        for key, (left, right) in EFFECTS.items():
            for arm in ("F2", "F1"):
                condition = arm + "_" + base
                cell = data["scores"][condition]["all"][key]
                rows.append(
                    dict(
                        panel=panel,
                        arm=arm,
                        neural_base=base,
                        primary=condition + "." + key == binding["endpoint"],
                        effect=key,
                        reference=left,
                        alternative=right,
                        mean_nats_per_target=cell["mean"],
                        ci95_low=cell["ci95"][0],
                        ci95_high=cell["ci95"][1],
                        **{d + "_mean": cell["by_domain"][d] for d in PAIRS},
                        split=binding["split"],
                        step=binding["step"],
                        records=110,
                        pairs=55,
                        targets=28160,
                        draws=10000,
                        seed=42,
                        source_sha256=PIN,
                    )
                )
    return rows
