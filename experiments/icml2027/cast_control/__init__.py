"""Registered CPU comparison. This module and the report use only the standard library."""

from collections import Counter
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from statistics import median

from restart_audit import check, digest, file_hash, read

HERE = Path(__file__).resolve().parent
POLICIES = "UTR"
ORDERS = ("UTR", "TRU", "RUT", "URT", "RTU", "TUR")
PAIRS = ("TR", "UT", "UR")
STAGES = ("prefill", "first", "first_including_prefill", "next63", "total")
DESIGN = "76ce78c727999b59dc404fee4e81195d279ce1e250a4e3bb88466a241ad7b641"
PRIOR = "2f203f0a9309a74230a43e5fd72508c0b9b41731d999742c3b01b40d8ff78e0a"
PROOF = "ddbd3ecf69c22b9edf756d4f68250c044873e943ddbbfec9867e3bbb4dd51481"
FROZEN = {
    "reader_cast/__init__.py": "1ded104c76135f9990c005f306374368ccd4c10a3aa558f9ca42efa060caeee1",
    "reader_cast/cache.py": "98d9d539a035bf932860b51f350a231cdcd8287826881fa715ca47cb8f68e575",
    "reader_cast/run.py": "9eea913a3cfbfe3875c75c99d15a7f66eddc7d734c5228bd332241f09920632e",
    "reader_cast/probe.py": "2e793482517c20f939def09e1912dc9da5522a00b546c387f0d12b21ec27ede0",
    "reader_cast/DESIGN.md": "8ac30bfa89920fb2a19c94f277247a4878951d2f266ff848e6d882e14bbe744d",
    "reader_cost/__init__.py": "429fb83f95e3e5a98a67845c5fccf3cf1211d2c866fd0fef7bbcab057a752de7",
    "reader_cost/DESIGN.md": "0167de24ea63013d9716b005f998c42dc34145aa9d4dc9cae55d15756607eccc",
    "decoder_checks/run.py": "95977e83a18bb6ea92c96c629288bceaa0b1de72e97399fc92deec252783bc50",
    "historical_reader/__init__.py": "a7544f4506707ed0d21c5c39b393771eb7ef9d80d6b0ab6748722d161cc0ea83",
    "historical_reader/files.json": "1b74f700537bb73fc2ba992a1903513e67b4e3db00c701470375f35f04d7e50f",
    "suffix_cache/engine.py": "f8ca663a2770f7c7dd655339ccd35dd28cdcf343dacec55f52bfd99fc611c555",
    "suffix_cache/index.py": "97427656f56a8060c6edc73c964f3dcbaea15034cece4e2f04131d28394c5448",
    "restart_audit/__init__.py": "108099d460c11d3af7e8f688813b56f964ad61c04dfcaf830dc2cde733eb8b90",
}


def binding():
    old = read(HERE.parent / "reader_cost/trained-8954.json", PRIOR)
    proof = read(HERE.parent / "decoder_checks/trained-8954.json", PROOF)
    files = {**FROZEN, **proof["frozen"]}
    check(
        file_hash(HERE / "DESIGN.md") == DESIGN
        and all(file_hash(HERE.parent / f) == pin for f, pin in files.items())
        and proof["passed"]
        and proof["step"] == 8954
        and old["checkpoint"] == proof["checkpoint"]
        and old["verification"] == PROOF,
        "protocol or original implementation drift",
    )
    return dict(
        design=DESIGN,
        reference=PRIOR,
        proof=PROOF,
        dependencies=digest(files),
        code={
            name: file_hash(HERE / name)
            for name in ("__init__.py", "__main__.py", "run.py", "verify.py")
        },
        step=8954,
        arm="F2",
        seed=42,
        device="cpu",
        threads=1,
        batch=1,
        split="synthetic",
        checkpoint=old["checkpoint"],
        fixture=old["fixture"],
        observed=old["observed"]["D"],
    )


def schedule():
    seq = POLICIES[-1] + "".join(ORDERS)
    check(
        set(ORDERS) == {"".join(t) for t in permutations(POLICIES)}
        and len(ORDERS) == 6
        and Counter(zip(seq, seq[1:]))
        == Counter({p: 3 for p in permutations(POLICIES, 2)}),
        "unbalanced predecessors",
    )


def checked_group(rows, order, signature):
    check(type(rows) is list and len(rows) == 3, "incomplete group")
    out = {}
    for trial, key in zip(rows, order, strict=True):
        check(
            type(trial) is dict
            and set(trial) == {"key", "signature", "cpu", "wall"}
            and trial["key"] == key
            and trial["signature"] == signature,
            "order or parity",
        )
        out[key] = {}
        for clock in ("cpu", "wall"):
            times = trial[clock]
            check(
                type(times) is list
                and len(times) == 3
                and all(type(t) is int and 0 < t < 2**63 for t in times)
                and sum(times) < 2**63,
                "expected positive integer nanoseconds",
            )
            a, b, c = times
            out[key][clock] = dict(
                zip(STAGES, (a, b, a + b, c, a + b + c), strict=True)
            )
    return out


def describe(values):
    return dict(
        median=float(median(values)),
        minimum=float(min(values)),
        maximum=float(max(values)),
    )


def summarize(warmup, measured, signature):
    schedule()
    checked_group(warmup, POLICIES, signature)
    check(type(measured) is list and len(measured) == len(ORDERS), "incomplete run")
    groups = [
        checked_group(rows, order, signature)
        for rows, order in zip(measured, ORDERS, strict=True)
    ]
    report = {}
    for clock in ("cpu", "wall"):
        stages = {}
        for stage in STAGES:
            ns = {key: [g[key][clock][stage] for g in groups] for key in POLICIES}
            pairs = {}
            for a, b in PAIRS:
                ratios = [Fraction(x, y) for x, y in zip(ns[a], ns[b], strict=True)]
                pairs[a + "_over_" + b] = dict(
                    **describe(ratios), values=list(map(float, ratios))
                )
            stages[stage] = dict(
                nanoseconds={k: describe(v) for k, v in ns.items()}, paired=pairs
            )
        report[clock] = stages
    return report
