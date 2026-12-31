"""Replay a fixed cache at two neural widths on the continuous training diagnostic."""

import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from source_65 import analysis as parent, run as packet
from donor_65.members import sha, read
from suffix_cache.engine import check, census, collect, distribution, winners, score, N
from suffix_cache.oracle import audit
from suffix_transfer.run import SOURCE

HERE = Path(__file__).resolve().parent
PLAN = "528ceb27c9dcd25741fc2010d45127a335d5c033bae13ad0fe0df1aeefa9ca75"
FIRST = "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073"
ARMS = ("F2", "F1")
READS = {"native16": "mid", "cued65": "cued"}
UNITS = 110


def material(root, pilot, step, folder, report, expected, profile, profile_pin):
    check(
        step in (8954, 10882) and (step == 10882 or expected == FIRST), "wrong archive"
    )
    proof = read(report, expected)
    parent_report, values, domains = packet.recover(
        root, pilot, folder, step, profile, profile_pin, proof["receipt"], True
    )
    check(
        parent_report == proof and parent_report["binding"]["not_before"] > step,
        "wrong exposure",
    )
    spec, docs, _ = packet.inputs.select(pilot)
    check(spec == read(packet.HERE / "inputs.json", packet.INPUTS), "roster drift")
    ids = np.stack([np.frombuffer(x, dtype="<u4") for x in docs])
    check(ids.shape == (UNITS, 65536) and int(ids.max()) < 248070, "wrong documents")
    check(parent.KINDS[0] == "live" and parent.READERS == ARMS, "wrong input axes")
    losses = {
        f"{a}_{k}": values[a][:, parent.CONDITIONS.index(v), 0, :]
        for a in ARMS
        for k, v in READS.items()
    }
    check(
        all(x.shape == (UNITS, N) and x.dtype == np.float64 for x in losses.values()),
        "unmatched labels",
    )
    return ids, losses, parent.checked_layout(domains)


def measures(base, values, old):
    check(
        base.shape == old.shape == (UNITS, N)
        and old.dtype == np.bool_
        and values.shape == (UNITS, 4, 3, N),
        "wrong history sizes",
    )
    out = dict(base=base)
    for j, policy in enumerate(("fixed", "static", "posterior")):
        short, med, full, swap = np.moveaxis(values[:, :, j], 1, 0)
        out.update(
            {
                policy + "_4": short,
                policy + "_16": med,
                policy + "_65": full,
                policy + "_donor": swap,
                policy + "_to16": short - med,
                policy + "_length": med - full,
                policy + "_gain": base - full,
                policy + "_swap": swap - full,
            }
        )
    out["over_fixed"] = out["fixed_65"] - out["posterior_65"]
    out["over_static"] = out["static_65"] - out["posterior_65"]
    out["extra"] = out["posterior_length"] - out["fixed_length"]
    out["older_correct"] = np.where(old, out["posterior_length"], 0.0)
    out["remaining"] = np.where(old, 0.0, out["posterior_length"])
    check(
        np.allclose(
            out["older_correct"] + out["remaining"],
            out["posterior_length"],
            rtol=0,
            atol=1e-12,
        ),
        "components",
    )
    return out


def sensitivity(delta, layout):
    x = delta.reshape(55, 2 * N).mean(1)
    omit = (x.sum() - x) / 54
    source = {}
    i = 0
    for d, n in layout:
        source[d] = float((x.sum() - x[i : i + n].sum()) / (55 - n))
        i += n
    check(i == 55, "incorrect groups")
    return dict(
        mean=float(x.mean()),
        median=float(np.median(x)),
        positives=int((x > 1e-12).sum()),
        negatives=int((x < -1e-12).sum()),
        ties=int((np.abs(x) <= 1e-12).sum()),
        omit_pair=[float(omit.min()), float(omit.max())],
        omit_domain=source,
    )


def summarize(d, layout):
    check(set(d) == {f"{a}_{k}" for a in ARMS for k in READS}, "reader roster")
    matrix = parent.weights(layout)
    raw = d.copy()
    for k in READS:
        left, right = d["F1_" + k], d["F2_" + k]
        raw["paired_" + k] = dict(
            base_F1_minus_F2=left["base"] - right["base"],
            posterior_F1_minus_F2=left["posterior_65"] - right["posterior_65"],
            gain_F2_minus_F1=right["posterior_gain"] - left["posterior_gain"],
            length_F2_minus_F1=right["posterior_length"] - left["posterior_length"],
        )
    result = parent.summarize(raw, layout, matrix)
    check(
        all(np.isfinite(x).all() for v in raw.values() for x in v.values()),
        "nonfinite loss",
    )

    def good(k, *fields):
        return all(result[k]["all"][f]["ci95"][0] > 0 for f in fields)

    return dict(
        scores=result,
        sensitivity={
            k: sensitivity(v["posterior_length"], layout) for k, v in d.items()
        },
        gates={
            k: dict(
                length=good(k, "posterior_length"),
                older=good(k, "posterior_gain", "posterior_length", "posterior_swap"),
                iteration=good(k, "over_fixed", "extra"),
            )
            for k in d
        },
    )


def paths(ids, base):
    check(
        ids.shape == (UNITS, 65536) and ids.dtype.kind in ("u", "i"),
        "unpaired token views",
    )
    layout = ("4", "16", "65", "donor")
    counts = {k: Counter() for k in layout}
    activations = np.zeros((UNITS, N), dtype=bool)
    data = {k: np.empty((UNITS, 4, 3, N), np.float64) for k in base}
    changed = strict = 0
    max_delta = max_res = 0.0
    for i, tokens in enumerate(ids):
        y = tokens[-N:]
        donor = np.concatenate((ids[i ^ 1, :49152], tokens[49152:]))
        check(
            np.array_equal(tokens[-16384:], donor[-16384:])
            and not np.array_equal(tokens, donor),
            "donation failed",
        )
        previous = None
        for q, x in enumerate((tokens[-4096:], tokens[-16384:], tokens, donor)):
            rows = collect(x)
            metrics, earlier = census(rows, len(x), y)
            counts[layout[q]].update(metrics)
            if q == 1:
                previous = rows
            elif q == 2:
                activations[i] = earlier
                for j, (a, b) in enumerate(zip(previous, rows, strict=True)):
                    changed += int(
                        dict(distribution(winners(a))) != dict(distribution(winners(b)))
                    )
                    strict += int(
                        any(
                            65536 - N + j - s > 16384 and val == int(y[j])
                            for s, val, _ in winners(b)
                        )
                    )
            for key, p in base.items():
                got, res = score(p[i], y, rows)
                reference, oracle = audit(x, p[i])
                check(
                    reference == rows and np.allclose(got, oracle, atol=1e-10, rtol=0),
                    "cache oracle",
                )
                data[key][i, q] = got
                max_delta = max(max_delta, float(np.abs(got - oracle).max()))
                max_res = max(max_res, float(res))
    stats = dict(
        activity={k: dict(v) for k, v in counts.items()},
        correct_older=int(activations.sum()),
        changed=changed,
        strict_age_correct=strict,
        history_count=UNITS * 4,
        paths=UNITS * 4 * len(base),
        max_abs_loss=max_delta,
        max_abs_product_residual=max_res,
    )
    return {k: measures(base[k], v, activations) for k, v in data.items()}, stats


def run(**params):
    torch.set_num_threads(1)
    check(
        sha(HERE / "DESIGN.md") == PLAN
        and all(sha(HERE.parent / "suffix_cache" / k) == v for k, v in SOURCE.items()),
        "changed protocol",
    )
    ids, base, layout = material(**params)
    d, stats = paths(ids, base)
    header = dict(
        plan=PLAN,
        implementation=sha(Path(__file__)),
        methods=SOURCE,
        inputs=packet.INPUTS,
        archive=params["expected"],
        profile=params["profile_pin"],
        step=params["step"],
        split="training diagnostic",
        shape=[UNITS, 65536],
        targets=UNITS * N,
        pairs=55,
        draws=10000,
        seed=42,
        endpoint="F2_native16.posterior_length",
        eligible_for_selection=False,
    )
    return dict(binding=header, audit=stats, **summarize(d, layout)), d


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "profile", "folder", "report"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--step", type=int, choices=(8954, 10882), required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--profile-pin", required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args()))[0], sort_keys=True, allow_nan=False, indent=2
        )
    )
