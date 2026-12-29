"""Independent aggregate arithmetic for three authenticated development runs only.

Use direct cluster resampling and original binary correctness flags. No inference,
model, approval, raw data loader, score threshold selection or held-out access.
"""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np

from .public import (
    CELLS,
    DRAWS,
    EFFECTS,
    LANGUAGES,
    LAYOUTS,
    LEGACY,
    PAIRED,
    ROOT,
    SEED,
    SOURCES,
    TASKS,
    check,
    match,
    metadata,
    read,
)


def verify_metric(col, point, samples):
    match(col["estimate"], point)
    for a, b in zip(col["ci95"], np.percentile(samples, (2.5, 97.5)), strict=True):
        match(a, b)


def compare(target, raw, indices, fields, old):
    # Each document has [field, cell including separate, numerator/denominator].
    need = raw.shape[0]
    check(
        target["documents"] == need and old["documents"] == need and indices.shape == (DRAWS, need),
        "resampling unit",
    )
    checked = 0
    for j, field in enumerate(fields):
        t = target["metrics"][field]
        dataset = raw[:, j]
        draws = dataset[indices].sum(axis=1)
        avg = dataset.sum(axis=0)
        rates = avg[:, 0] / avg[:, 1]
        sampled = draws[:, :, 0] / draws[:, :, 1]
        for i, key in enumerate(CELLS):
            verify_metric(t["cells"][key], rates[i], sampled[:, i])
        for key, coefs in EFFECTS.items():
            verify_metric(
                t["contrasts"][key],
                sum(rates[i] * v for i, v in enumerate(coefs)),
                sampled[:, :4] @ coefs,
            )
        verify_metric(old["metrics"][field], rates[3] - rates[4], sampled[:, 3] - sampled[:, 4])
        checked += len(CELLS) + len(EFFECTS) + 1
    return checked


def packet(folder, role):
    source, pin = SOURCES[role]
    info = read(folder / "complete.json", pin)
    part = read(folder / "progress.json", info["progress"])
    check(part["source"] == info["source"] and len(part["rows"]) == 72, "incomplete sealed packet")
    return part["rows"]


def entry(a, b, h, patterns):
    check(
        a["tokens"] == b["tokens"] == h["tokens"] and a["native"] == h["native"],
        "unmatched historical score",
    )
    check(
        b["changed_companion"] == h["changed_companion"] and a["pair"][0] == b["pair"][0],
        "first page changed",
    )
    cells = (a["native"], a["mixed"], b["native"], b["mixed"], h["mixed"])
    flags = [m["exact"] for m in cells]
    check(all(type(z) is int and z in (0, 1) for z in flags), "invalid correctness")
    patterns["".join(map(str, flags))] += 1
    n = a["tokens"]
    return np.array(
        [
            [[m[key] * weight, weight] for m in cells]
            for key, weight in (("exact", 1), ("first", 1), ("causal_nll", n))
        ],
        dtype=np.float64,
    )


def samples(groups, size):
    r = np.random.default_rng(SEED)
    return np.hstack([j * size + r.integers(size, size=(DRAWS, size)) for j in range(groups)])


def replay(lexical, protected, original):
    auth = read(ROOT / "shared-generation.json", PAIRED)
    metadata(auth)
    left, right = packet(lexical, "native"), packet(protected, "protected")
    receipt = read(original / "complete.json", LEGACY)
    prior = read(original / "private.json", receipt["predictions"])
    counter = {k: Counter() for k in (*TASKS, *LAYOUTS)}
    strata = {(lang, task): [] for lang in LANGUAGES for task in TASKS}
    single = {n: {k: [] for k in LANGUAGES} for n in LAYOUTS}
    check(len(prior["linked"]) == 32 and len(prior["single"]) == 40, "reference coverage")
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        check(a["key"] == b["key"] and a["label"] == b["label"], "input order")
        if i < 32:
            h = prior["linked"][i]
            check(
                a["label"] == "linked"
                and a["key"]["document"] == {k: v for k, v in h.items() if k != "answers"}
                and len(h["answers"]) == 16,
                "linked record",
            )
            task = h["task"]
            unit = np.stack(
                [
                    entry(x, y, z, counter[task])
                    for x, y, z in zip(a["result"], b["result"], h["answers"], strict=True)
                ]
            )
            strata[h["domain"], task].append(unit)
        else:
            h = prior["single"][i - 32]
            check(
                a["label"] == "single"
                and a["key"] == h["identity"] == a["result"]["identity"] == b["result"]["identity"],
                "key order",
            )
            lang = h["identity"]["domain"]
            for name in LAYOUTS:
                single[name][lang].append(
                    entry(
                        a["result"]["scores"][name],
                        b["result"]["scores"][name],
                        h["scores"][name],
                        counter[name],
                    )
                )
    check(
        all(len(g) == 4 for g in strata.values())
        and all(len(g) == 20 for d in single.values() for g in d.values()),
        "unbalanced groups",
    )
    x = np.stack([doc for g in strata.values() for doc in g])
    fold = samples(8, 4)
    l = auth["results"]["linked"]
    h = auth["historical"]["linked"]
    fields = ("exact", "first", "causal_nll")
    panels = 0
    panels += compare(l["overall"], x.sum(axis=1), fold, fields, h["overall"])
    panels += compare(l["first_query"], x[:, 0], fold, fields, h["first_query"])
    for key, axis, names in (("domains", 0, LANGUAGES), ("tasks", 1, TASKS)):
        for name in names:
            keep = [i for i, k in enumerate(strata) if k[axis] == name]
            pick = np.hstack([4 * i + np.arange(4) for i in keep])
            # Re-index the same draws within a subgroup, preserving document pairs.
            local = np.hstack(
                [fold[:, 4 * i : 4 * i + 4] - 4 * i + 4 * j for j, i in enumerate(keep)]
            )
            panels += compare(l[key][name], x[pick].sum(axis=1), local, fields, h[key][name])
    l = auth["results"]["single"]
    h = auth["historical"]["single"]
    draw = samples(2, 20)
    tests = {}
    for name in LAYOUTS:
        trial = np.stack([item for g in single[name].values() for item in g])
        tests[name] = trial
        panels += compare(l[name], trial, draw, fields, h[name])
    net = tests["original"][:, :1].copy()
    net[..., 0] -= tests["removed"][:, :1, ..., 0]
    panels += compare(l["net"], net, draw, ("net_exact",), h["net"])
    for i, lang in enumerate(LANGUAGES):
        sl = slice(20 * i, 20 * i + 20)
        panels += compare(
            l["net_by_language"][lang],
            net[sl],
            draw[:, sl] - 20 * i,
            ("net_exact",),
            h["net_by_language"][lang],
        )
    return dict(
        source=PAIRED,
        development_only=True,
        approvals=False,
        cells=[*CELLS, "separate_copy"],
        checked_intervals=panels,
        correctness=counter,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("lexical", "protected", "original", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()
    f = args.out
    check(
        f.is_absolute()
        and not f.is_symlink()
        and not f.exists()
        and not any(
            f.resolve().is_relative_to(p.resolve())
            for p in (args.lexical, args.protected, args.original, ROOT.parents[2])
        ),
        "external destination",
    )
    data = replay(args.lexical, args.protected, args.original)
    with f.open("x") as handle:
        json.dump(data, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(data["checked_intervals"], "paired intervals reproduced")
