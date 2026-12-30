"""Recompute each registered ordinary-text contrast by direct paired resampling.

Use the three existing, fully verified CPU runs. No model, tokenizer, raw examples,
raw corpus access, state mutation, threshold selection or additional estimator.
"""

from pathlib import Path
import argparse
import json
from hashlib import sha256

import numpy as np

from .public import CELLS, EFFECTS, DRAWS, SEED, ROOT, check, match, read
from .recheck import verify_metric
from .text_release import SOURCE, PAIR, EARLIER, DOMAINS, lengths, verify


def load_records(folder, route):
    source, pin = SOURCE[route]
    ticket = read(folder / "complete.json", pin)
    stream = read(folder / "progress.json", ticket["progress"])
    raw = json.dumps(ticket["source"], sort_keys=True, separators=(",", ":")).encode()
    check(
        ticket["source"] == stream["source"] and sha256(raw).hexdigest() == source, "route identity"
    )
    rows = stream["rows"]
    check(len(rows) == 128 and all(r["label"] == "text" for r in rows), "incomplete study")
    return {n: [x for r in rows for x in r["result"][n]] for n in lengths}


def historical(folder):
    ticket = read(folder / "complete.json", EARLIER)
    return read(folder / "private.json", ticket["hashes"]["private.json"])


def draws(values, ids):
    """Index within each domain. Never build the multiplicity matrix used by the worker."""
    check(values.shape[:2] == (4, 64) and ids.shape == (4, DRAWS, 64), "draw shape")
    result = np.empty((4, DRAWS, values.shape[-1]), dtype=np.float64)
    for i in range(4):
        for start in range(0, DRAWS, 250):
            sel = ids[i, start : start + 250]
            result[i, start : start + 250] = values[i, sel].mean(axis=1)
    return values.mean(axis=1), result


def verify_arms(record, means, values):
    point = means.mean(axis=0)
    sample = values.mean(axis=0)
    for k, name in enumerate(CELLS):
        verify_metric(record["cells"][name], point[k], sample[:, k])
    for name, coef in EFFECTS.items():
        verify_metric(record["contrasts"][name], point[:4] @ coef, sample[:, :4] @ coef)
    return len(CELLS) + len(EFFECTS)


def verify_old(record, means, values):
    match(record["mean"], means.mean())
    for a, b in zip(
        record["interval95"], np.percentile(values.mean(axis=0), [2.5, 97.5]), strict=True
    ):
        match(a, b)
    return 1


def reconstruct(left, right, earlier):
    full = []
    idle = []
    same = changes = 0
    for x, y, z in zip(left, right, earlier, strict=True):
        check(
            all(x[k] == y[k] == z[k] for k in ("fingerprint", "suffix"))
            and x["native_active"] == z["native_active"]
            and x["changed_companion"] == 0
            and len(x["pairs"]) == len(y["pairs"]) == 8
            and y["changed_companion"]
            == sum(a != b for a, b in zip(x["pairs"], y["pairs"], strict=True))
            and all(y[k] == z[k] for k in ("mass", "gold_mass", "correct_top", "wrong_top")),
            "historical alignment",
        )
        a = x["native_nll"]
        b = y["native_nll"]
        values = [a, x["mixed_nll"], b, y["mixed_nll"], a + z["delta"]]
        for row in (x, y):
            match(row["native_nll"], row["native_active"] + row["inactive_nll"])
            match(row["mixed_nll"], row["native_nll"] + row["delta"])
        changes += y["changed_companion"]
        same += int(y["changed_companion"] == 0)
        full.append(values)
        idle.append([x["inactive_nll"]] * 2 + [y["inactive_nll"]] * 2 + [x["inactive_nll"]])
    return np.array(full).reshape(4, 64, 5), np.array(idle).reshape(4, 64, 5), same, changes


def reproduce(p, left, right, old):
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0, 64, size=(4, DRAWS, 64))
    paired = p["results"]
    history = p["historical"]
    check(
        len(left["4096"]) == len(left["16384"]) == 256
        and all(
            x["suffix"] == y["suffix"] for x, y in zip(left["4096"], left["16384"], strict=True)
        ),
        "unmatched context window",
    )
    checked = 0
    by_cap = {}
    for n in lengths:
        full, idle, same, changes = reconstruct(left[n], right[n], old[n])
        h = history["lengths"][n]
        row = paired[n]
        check(
            h["identical_pair_sequences"] == same and row["changed_companion"] == changes,
            "routing count",
        )
        avg, sample = by_cap[n] = draws(full / 256, ids)
        checked += verify_arms(row["full"], avg, sample)
        checked += verify_arms(row["inactive"], *draws(idle / 224, ids))
        checked += verify_arms(row["active"], *draws((full - idle) / 32, ids))
        for j, dom in enumerate(DOMAINS):
            idx = slice(j, j + 1)
            checked += verify_arms(row["domains"][dom], avg[idx], sample[idx])
        for a, b, context in (
            (3, 4, h),
            (1, 0, paired["native_copy_effects"][n]),
            (3, 2, paired["protected_copy_effects"][n]),
        ):
            mu, rr = avg[:, a] - avg[:, b], sample[:, :, a] - sample[:, :, b]
            checked += verify_old(context["delta" if b == 4 else "equal_domain"], mu, rr)
            for j, dom in enumerate(DOMAINS):
                v = context["domains"][dom]
                checked += verify_old(
                    v if b == 4 else v["nll_change"], mu[j : j + 1], rr[j : j + 1]
                )
    means, replicates = [x - y for x, y in zip(by_cap["4096"], by_cap["16384"], strict=True)]
    checked += verify_arms(paired["short_minus_full"], means, replicates)
    checked += verify_old(
        history["short_minus_full"],
        means[:, 3] - means[:, 4],
        replicates[:, :, 3] - replicates[:, :, 4],
    )
    for a, b, name in ((0, 1, "native_copy_effects"), (2, 3, "protected_copy_effects")):
        checked += verify_old(
            paired[name]["additional_change_16k_minus_4k"],
            means[:, a] - means[:, b],
            replicates[:, :, a] - replicates[:, :, b],
        )
    check(checked == 183, "incomplete interval inventory")
    return checked


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("native", "protected", "earlier"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    p = read(ROOT / "shared-text.json", PAIR)
    verify(p)
    print(
        reproduce(
            p,
            load_records(args.native, "native"),
            load_records(args.protected, "protected"),
            historical(args.earlier),
        ),
        "text estimates and intervals reproduced",
    )


if __name__ == "__main__":
    main()
