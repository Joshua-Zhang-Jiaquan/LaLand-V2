"""Paired screen comparisons at the same seed and 268,435,456 consumed positions.

Only this module reads case-level data for the comparison. Persist aggregate
output and pin both checkpoint identities before any continuation.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from campaign.matrix import ANCHORS, catalog, experiment
from ops.controller import digest, read, require, save
from ops.report import DOMAINS, causal_development
from training.config import INVENTORY, LINKS, LONG_DEV
from .scoring import effects
from .linked_delta import linked_effects

SUBJECT = "a1r1-w5"
RELEASE = "06ca946929110acb26b94843ac9e5b1354330afc3a11aab657c4ac9ad7559256"
ORIGIN = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"


LATENT_RELEASE = "03e632bba99bb0ea70c31db5d57fa6c1a504a58e439230359cb0aace443c3990"
LATENT_ORIGIN = "ebdcad00e9cfa5adfda921433c6fbeea4f4de9b0331c2f70b8ae236fec4689d0"
TRAINERS = {
    "research": "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284",
    "controls": "1c52153591857888b0c87a7e86747c52c2a87a501678bf6bb96c92affdbec0f9",
}


def screen_origin(label, architecture):
    """Only S23 and S24 require the preannounced teacher-placement adapter."""
    latent = label in ("23-latent", "24-latent-persistent")
    require(
        latent == (architecture.get("refinement") == "diffusion"),
        "unexpected target placement",
    )
    return (LATENT_ORIGIN, LATENT_RELEASE) if latent else (ORIGIN, RELEASE)


def schedules(anchor=None):
    require(anchor is None or anchor in ANCHORS, "unknown route")
    pairs = [
        (8, 7),
        (9, 8),
        (10, 8),
        (11, 8),
        (11, 9),
        (11, 10),
        (12, 8),
        (13, 11),
        (13, 12),
        (14, 8),
        (15, 8),
        (16, 7),
        (17, 8),
        (17, 14),
        (17, 15),
        (18, 8),
        (19, 8),
        (20, 8),
    ]
    if anchor:
        base = int(anchor[:2])
        pairs.extend(
            [
                (21, base),
                (22, 21),
                (23, 21),
                (24, 22),
                (24, 23),
                (25, base),
                (26, 25),
                (26, 21),
                (27, base),
                (28, 27),
                (28, 21),
                (29, 25),
                (29, 27),
                (30, 29),
                (30, 28),
                (30, 26),
                (31, 21),
                (32, 21),
                (33, 21),
            ]
        )
        pairs.extend((base, j) for j in range(34, 39))
        pairs.extend((21, j) for j in range(34, 39))
    return pairs


def expected_annotation(architecture):
    return LINKS if architecture.get("supervision") in ("evidence", "both") else None


def verify_screen(root, reports, label, architecture):
    spec = experiment(label, architecture, SUBJECT)
    name = spec["id"]
    path = reports / (name + ".json")
    r = read(path)
    run = root / "results" / name
    side = read(run / "step-000512.json")
    packet = r["receipt"]
    commit, release = screen_origin(label, architecture)
    require(
        r["split"] == "development"
        and r["status"] == "complete"
        and r["step"] == side["step"] == 512
        and r["positions"] == side["tokens"] == 268435456
        and r["seed"] == side["seed"] == 42
        and r["world"] == side["world"] == 8
        and abs(r["params"] / 199635840 - 1) <= 0.02
        and packet["commit"] == commit
        and packet["release"] == side["release_sha256"] == release
        and packet["id"] == name
        and r["recipe"] == side["recipe"]
        and r["checkpoint"] == side["sha256"]
        and r["source"] == side["source"] == TRAINERS[spec["config"]["model"]]
        and (side["inventory"], side["long_dev"], side["annotations"])
        == (INVENTORY, LONG_DEV, expected_annotation(architecture)),
        "unverified development source",
    )
    requested = root / "ledger" / name / "001/spec.json"
    require(
        read(requested) == spec and digest(requested) == packet["spec"],
        "modified registered recipe",
    )
    require(r["intervals"][-1]["last"] == 512, "missing final interval")
    raw = read(run / "dev-512.json")
    dev = causal_development(raw, spec["config"]["model"])
    require(
        dev == r["intervals"][-1]["development"]
        and dev["split"] == "development"
        and dev["span"] == 16384
        and dev["retrieve"]
        and not dev["linked"]["oracle"],
        "different development endpoint",
    )
    return (
        raw,
        dict(
            report=digest(path),
            checkpoint=r["checkpoint"],
            data=side["data"],
            source=r["source"],
            step=512,
            arm=name,
            screen=side["screen"],
        ),
    )


def probe_delta(a, b):
    def index(rows):
        table = {(r["domain"], r["id"]): r for r in rows}
        require(
            len(rows) == 40 and set(table) == {(d, i) for d in DOMAINS[:2] for i in range(20)},
            "single-key panel",
        )
        return table

    left, right = index(a), index(b)
    for k, x in left.items():
        y = right[k]
        require(all(x[h] == y[h] for h in ("source", "gap", "span")), "unmatched single-key origin")
        require(
            all(
                t[f] in (0, 1) for t in (x, y) for f in ("exact", "removed", "latest", "unrelated")
            ),
            "invalid success",
        )
    draws = np.random.default_rng(42).integers(20, size=(2, 10000, 20))
    stats = {}
    for metric in ("exact", "net", "latest", "unrelated", "hit", "region_hit"):

        def value(t):
            return t["exact"] - t["removed"] if metric == "net" else t[metric]

        if metric in ("hit", "region_hit") and any(
            t[metric] is None for t in [*left.values(), *right.values()]
        ):
            continue
        v = np.array(
            [[value(left[d, i]) - value(right[d, i]) for i in range(20)] for d in DOMAINS[:2]],
            dtype=float,
        )
        sample = v[np.arange(2)[:, None, None], draws].mean((0, 2))
        stats[metric] = dict(
            estimate=float(v.mean()),
            ci95=np.quantile(sample, [0.025, 0.975]).tolist(),
            domains=dict(zip(DOMAINS[:2], v.mean(1).tolist(), strict=True)),
        )
    return stats


def compare(a, b):
    require(
        all(a[k] == b[k] for k in ("tokenizer", "panel", "protocol", "span"))
        and a["linked"]["bindings"] == b["linked"]["bindings"],
        "unpaired dev identity",
    )
    language = effects(a["rows"], b["rows"])
    linked = linked_effects(a["linked"]["records"], b["linked"]["records"])
    for metric, key in (("learned_causal_nll", "causal_nll"), ("learned_exact", "exact")):
        expected = a["linked"]["overall"]["learned"][key] - b["linked"]["overall"]["learned"][key]
        require(
            math.isclose(linked[metric]["estimate"], expected, abs_tol=1.0e-9),
            "linked score mismatch",
        )
    require(
        math.isclose(language["long_nll"]["estimate"], a["causal"] - b["causal"], abs_tol=1.0e-9),
        "causal score mismatch",
    )
    return dict(language=language, linked=linked, single_key=probe_delta(a["trials"], b["trials"]))


def build(root, reports, anchor=None):
    rows, ids = {}, {}
    for label, arch in catalog(anchor).items():
        if not (reports / f"s{label}-s42.json").exists():
            continue
        n = int(label[:2])
        raw, ident = verify_screen(root, reports, label, arch)
        require(
            not ids or all(ident[k] == next(iter(ids.values()))[k] for k in ("data", "screen")),
            "unequal training inputs",
        )
        rows[n], ids[n] = raw, ident
    pairs = {
        f"{x:02d}-{y:02d}": compare(rows[x], rows[y])
        for x, y in schedules(anchor)
        if x in rows and y in rows
    }
    require(pairs, "need at least one registered pair")
    return dict(
        split="development",
        anchor=anchor,
        step=512,
        seed=42,
        positions=268435456,
        bootstrap=dict(
            draws=10000,
            unit="document",
            language_seed=77,
            linked_and_probe_seed=42,
            language_strata="domain",
            linked_strata="domain and task",
            single_key_strata="language",
        ),
        runs={f"{k:02d}": v for k, v in ids.items()},
        contrasts=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("private", "reports", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--anchor", type=Path)
    args = p.parse_args()
    selected = None
    if args.anchor:
        from campaign.anchor import compare as select

        expected = select({a: read(args.reports / f"s{a}-s42.json") for a in ANCHORS})
        require(expected == read(args.anchor), "anchor mismatch")
        selected = expected["anchor"]
    save(args.out, build(args.private, args.reports, selected), exclusive=True)
