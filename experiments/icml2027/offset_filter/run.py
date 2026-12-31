"""Compare offset carry against frozen lexical baselines on development only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from donor_65.members import read, sha
from suffix_cache.engine import check, collect, score as lexical, N
from suffix_cache.oracle import audit
from suffix_transfer import run as prior
from . import score

HERE = Path(__file__).resolve().parent
PLAN = "73033396913141af4d9be8591b71cc2c5ac4cfe204108da7acead7aebccfcfc6"
FILTER = "4a2c2a7b332d06a49ebea1f6efdc37a0c121f9d2eccec3b39a31507f5408fe55"
REFERENCE = "9b4f8c8b530a7cfef2fa0519fd7244d8b7410209cb87566df7e9e87b068bc4a8"
PLAIN = ("fixed", "posterior", "strength")
MATCHED = ("uniform", "newest")
CONTROLS = PLAIN + MATCHED
METRICS = ("offset", *CONTROLS)
FLAGS = ("active", "split", "carry_split", "changed_uniform", "changed_newest")
ARMS = ("F1", "F2")


def checked_score(doc, base, postings):
    """Use only authenticated rows. Validate the control NLL for every target."""
    exact, reference = audit(doc, base)
    check(exact == postings, "disagreement with chronological prefix scan")
    observed = doc[-N:]
    old, _ = lexical(base, observed, postings)
    check(np.allclose(old, reference, rtol=0, atol=1e-10), "control mismatch")
    output = score(base, observed, postings)
    output["fixed"], output["posterior"] = old[0], old[2]
    output["active"] = output["carry"] > 0
    output["carry_split"] = output["active"] & output["split"]
    for key in METRICS:
        x = output[key]
        check(
            x.shape == (N,) and np.isfinite(x).all() and x.min() >= -1e-12,
            "invalid NLL",
        )
    for key in MATCHED:
        flag = output["changed_" + key]
        check(
            not (flag & ~output["carry_split"]).any()
            and np.array_equal(output[key][~flag], output["offset"][~flag]),
            "difference without pooled change",
        )
    return output


def slots(delta):
    check(
        delta.shape == (prior.DOCS, N) and np.isfinite(delta).all(), "target alignment"
    )
    block = delta.reshape(prior.DOCS, 8, 32)
    all_slots = delta.mean(1)
    first = block[:, :, 0].mean(1)
    later = block[:, :, 1:].mean((1, 2))
    check(
        np.allclose((first + 31 * later) / 32, all_slots, atol=1e-12, rtol=0),
        "block reconstruction",
    )
    return {"all": all_slots, "first": first, "later": later}


def decision(primary):
    """The simple and equal-mass comparisons are separate requirements."""
    lower = {key: primary["vs_" + key + "_all"]["ci95"][0] for key in CONTROLS}
    check(all(np.isfinite(x) for x in lower.values()), "nonfinite interval")
    plain = all(lower[k] > 0 for k in PLAIN)
    matched = all(lower[k] > 0 for k in MATCHED)
    return dict(
        positive_over_simple=plain,
        positive_over_both_controls=matched,
        advance=plain and matched,
    )


def summarize(records):
    check(len(records) == prior.DOCS, "incomplete panel")
    raw = {k: np.stack([x[k] for x in records]) for k in (*METRICS, *FLAGS)}
    offset = raw["offset"]
    rows = {k: raw[k].mean(axis=1) for k in METRICS}
    for k in CONTROLS:
        for part, x in slots(raw[k] - offset).items():
            rows["vs_" + k + "_" + part] = x
    counts = {}
    for name, group in (
        ("all", slice(None)),
        *((d, slice(j * 59, (j + 1) * 59)) for j, d in enumerate(prior.DOMAINS)),
    ):
        counts[name] = {"targets": int(offset[group].size)}
        for k in FLAGS:
            flags = raw[k][group]
            check(flags.dtype == np.bool_, "nonboolean flags")
            counts[name][k] = int(flags.sum())
        for k in MATCHED:
            change = raw["changed_" + k][group]
            counts[name][k + "_documents"] = int(change.any(1).sum())
            counts[name][k + "_observed_nll_changed"] = int(
                (np.abs(raw[k][group] - offset[group]) > 1e-12).sum()
            )
    return rows, counts


def inputs(root, pilot, archive):
    reference = read(prior.HERE / "paired-8834.json", REFERENCE)
    check(
        sha(HERE / "DESIGN.md") == PLAN
        and sha(HERE / "__init__.py") == FILTER
        and sha(Path(prior.__file__)) == reference["analysis"]
        and sha(prior.HERE / "DESIGN.md") == reference["protocol"]
        and reference["priors"] == prior.PUBLIC
        and reference["split"] == "development"
        and prior.HORIZONS == (4096, 16384)
        and tuple(prior.PUBLIC) == ARMS
        and all(
            sha(HERE.parent / "suffix_cache" / p) == v
            for p, v in reference["source"].items()
        ),
        "source identity",
    )
    arms = {a: prior.restore(root, pilot, archive, a) for a in ARMS}
    for k, v in prior.analyze(arms).items():
        check(v == reference[k], "failed full paired lexical reproduction")
    return arms, reference


def compare(arms, reference):
    docs = arms["F2"][0]
    check(
        docs.shape == (prior.DOCS, 16384) and np.array_equal(arms["F1"][0], docs),
        "unpaired documents",
    )
    readers = {a: {} for a in ARMS}
    previous = {}
    for width in prior.HORIZONS:
        scored = {a: [] for a in ARMS}
        for i, doc in enumerate(docs[:, -width:]):
            postings = collect(doc)
            for a in ARMS:
                scored[a].append(checked_score(doc, arms[a][1][i], postings))
        for a in ARMS:
            rows, events = summarize(scored[a])
            aggregate = prior.summarize(rows)
            for k in ("fixed", "posterior"):
                old = reference["readers"][a][f"{k}_{width // 1024}"]
                check(
                    aggregate[k]["mean"] == old["mean"]
                    and aggregate[k]["by_domain"] == old["by_domain"]
                    and np.allclose(
                        aggregate[k]["ci95"], old["ci95"], rtol=0, atol=1e-12
                    ),
                    "frozen baseline mismatch",
                )
            readers[a][str(width)] = dict(events=events, results=aggregate)
            if a in previous:
                differences = {
                    k: rows[k] - previous[a][k] for k in rows if k.startswith("vs_")
                }
                differences["offset_4k_minus_16k"] = (
                    previous[a]["offset"] - rows["offset"]
                )
                readers[a]["extra"] = prior.summarize(differences)
            else:
                previous[a] = rows
    return readers


def run(root, pilot, archive):
    torch.set_num_threads(1)
    arms, reference = inputs(root, pilot, archive)
    readers = compare(arms, reference)
    return dict(
        protocol=PLAN,
        scorer=FILTER,
        reference=REFERENCE,
        program=sha(Path(__file__)),
        split="development",
        step=8834,
        seed=42,
        draws=10000,
        documents=prior.DOCS,
        targets=prior.DOCS * N,
        domains=list(prior.DOMAINS),
        direct_scans=2 * len(ARMS) * prior.DOCS,
        readers=readers,
        decision=decision(readers["F2"]["16384"]["results"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for arg in ("root", "pilot", "archive"):
        parser.add_argument("--" + arg, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, allow_nan=False, indent=2
        )
    )
