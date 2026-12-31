"""Paired ordinary development results with pinned checkpoints at each width."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import boundary_snapshot as b
from boundary_snapshot.report import report as verified_boundaries
from donor_65.members import sha, read, require
from restart_audit.payloads import folder
import wide_effect
import wide_save
from window_gain import ARMS, cases, digest, progression

HERE = Path(__file__).resolve().parent
PROFILES = {
    11002: 10882,
    11394: 11002,
    11514: 11394,
    11650: 11514,
    11770: 11650,
    11778: 11770,
}
SAVES = {
    11008: 11002,
    11136: 11002,
    11264: 11002,
    11392: 11002,
    11520: 11514,
    11648: 11514,
}
ANCHORS = {**PROFILES, **SAVES}
COHORT = {"flat": ARMS[:2], "hierarchy": ARMS[2:], "all": ARMS}
CASES = "0ba7384a55db25492083cab59fee4d602cb1850cde54abe528c53f8491a6500e"


def receipt(root, arm, n, evidence, prior=None):
    base = folder(root, arm)
    if n in SAVES:
        row = wide_save.inspect(root, arm, n, prior=prior)
    else:
        require(
            prior is None and (arm, n) in evidence, "profile needs a verified boundary"
        )
        manifest = evidence[arm, n]
        fp = b.HERE / "evidence" / f"{arm}-{n}.json"
        require(b.read(fp) == manifest, "boundary file changed")
        row = dict(
            arm=arm,
            step=n,
            size=manifest["bytes"],
            sha256=manifest["checkpoint"],
            sidecar=manifest["sidecars"]["current"],
            dev=manifest["sidecars"]["development"],
            positions=manifest["positions"],
            nll=manifest["development_nll"],
            boundary=sha(fp),
        )
    meta = read(base / f"step-{n:06d}.json", row["sidecar"])
    dev = read(base / f"dev-{n}.json", row["dev"])
    if n not in SAVES:
        b.link(meta, n, arm, base.name)
        require(
            (
                dev["promotion"] is manifest["reported_gate"]
                if "promotion" in dev
                else manifest["reported_gate"] is None
            ),
            "changed decision",
        )
    require(
        meta["step"] == n
        and meta["seed"] == 42
        and meta["recipe"]["arm"] == arm
        and meta["tokens"] == row["positions"] == b.positions(n)
        and meta["sha256"] == row["sha256"]
        and meta["hours"] == dev["hours"]
        and dev["protocol"] == "causal-prefix-v1"
        and dev["decoder"] == "ar"
        and dev["world"] == 8
        and dev["split"] == "development"
        and dev["span"] == next(s.width for s in b.cost.STAGES if s.start <= n <= s.end)
        and dev["retrieve"] is (n not in SAVES)
        and dev["causal"] == row["nll"] == dev["metrics"]["long"]["nll"]
        and cases(dev["rows"], "rows", 16384) == CASES,
        "unverified ordinary development observation",
    )
    return row, digest(meta["data"]), dev


def combine(current, reference, step):
    require(
        type(step) is int
        and step in ANCHORS
        and tuple(current) in COHORT.values()
        and tuple(reference) == tuple(current),
        "wrong checkpoint or arm",
    )
    entries = []
    sets = []
    for at, cohort in ((ANCHORS[step], reference), (step, current)):
        saved, corpus, reports = zip(*cohort.values(), strict=True)
        require(
            len(set(corpus)) == 1
            and b.pin(corpus[0])
            and len({s["sha256"] for s in saved}) == len(saved)
            and all(
                s["arm"] == arm
                and s["step"] == at
                and s["positions"] == b.positions(at)
                and b.pin(s["sha256"])
                and b.pin(s["dev"])
                and b.pin(s["sidecar"])
                and s["size"] > 0
                for arm, s in zip(cohort, saved, strict=True)
            ),
            "unmatched exposures or inputs",
        )
        entries.append(
            dict(
                step=at,
                positions=b.positions(at),
                corpus=corpus[0],
                observations=list(saved),
            )
        )
        sets.append({a: r["rows"] for a, r in zip(cohort, reports, strict=True)})
    require(
        len({x["sha256"] for t in entries for x in t["observations"]})
        == 2 * len(current),
        "repeated model snapshot",
    )
    stats = wide_effect.summarize(sets[1], sets[0])
    require(stats["cases"] == CASES, "wrong document selection")
    effects = stats["effects"]["all"]
    for i, tag in enumerate(("_anchor_16K", "_16K")):
        for rec in entries[i]["observations"]:
            require(
                math.isclose(
                    effects[rec["arm"] + tag]["mean"],
                    rec["nll"],
                    abs_tol=2e-12,
                    rel_tol=0,
                ),
                "changed NLL",
            )
    return dict(
        version="wide-ordinary-v1",
        anchor=entries[0],
        current=entries[1],
        training_width=next(s.width for s in b.cost.STAGES if s.start <= step <= s.end),
        numpy=str(np.__version__),
        code=digest(
            [
                sha(Path(p))
                for p in (
                    __file__,
                    wide_effect.__file__,
                    wide_save.__file__,
                    wide_save.text.__code__.co_filename,
                    progression.__file__,
                    cases.__code__.co_filename,
                )
            ]
        ),
        results=stats,
    )


def run(root, step, group, prior=None, pin=None):
    require(
        type(step) is int
        and step in ANCHORS
        and group in COHORT
        and (
            (prior is None and pin is None)
            or (step in SAVES and prior is not None and b.pin(pin))
        ),
        "invalid checkpoint or unwitnessed history",
    )
    seen = {}
    if prior is not None:
        old = read(prior, pin)
        require(
            old["version"] == "wide-ordinary-v1"
            and old["current"]["step"] == step
            and tuple(old["results"]["arms"]) == COHORT[group],
            "wrong archived snapshot",
        )
        seen = {r["arm"]: r for r in old["current"]["observations"]}
        require(tuple(seen) == COHORT[group], "wrong priors")
    manifest = verified_boundaries()
    x = {a: receipt(root, a, step, manifest, seen.get(a)) for a in COHORT[group]}
    y = {a: receipt(root, a, ANCHORS[step], manifest) for a in COHORT[group]}
    new = combine(x, y, step)
    require(prior is None or digest(new) == digest(old), "changed replay")
    return new


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--step", type=int, choices=sorted(ANCHORS), required=True)
    cli.add_argument("--group", choices=COHORT, required=True)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--pin")
    print(
        json.dumps(
            run(**vars(cli.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
