"""Replay the generated full-window workload. No dataset access."""

import argparse
from dataclasses import astuple
import gc
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

from dual_greedy import Session
import reader_cost as ref
from restart_audit import check, digest, file_hash, read

from .cache import request
from .probe import Probe, PHASES

HERE = Path(__file__).resolve().parent
DESIGN = "8ac30bfa89920fb2a19c94f277247a4878951d2f266ff848e6d882e14bbe744d"
REFERENCE = "2f203f0a9309a74230a43e5fd72508c0b9b41731d999742c3b01b40d8ff78e0a"
READER = "429fb83f95e3e5a98a67845c5fccf3cf1211d2c866fd0fef7bbcab057a752de7"
LAUNCH = "a7544f4506707ed0d21c5c39b393771eb7ef9d80d6b0ab6748722d161cc0ea83"
ORDERS = ("UR", "RU")


def reference(checkpoint, x, y):
    check(
        file_hash(HERE / "DESIGN.md") == DESIGN
        and file_hash(HERE.parent / "historical_reader/__init__.py") == LAUNCH
        and file_hash(Path(ref.__file__)) == READER
        and file_hash(ref.HERE / "DESIGN.md") == ref.DESIGN
        and file_hash(HERE.parent / "decoder_checks/run.py") == ref.READER,
        "protocol or source drift",
    )
    proof = read(HERE.parent / "decoder_checks/trained-8954.json", ref.PROOF)
    old = read(ref.HERE / "trained-8954.json", REFERENCE)
    check(
        proof["passed"]
        and proof["step"] == 8954
        and proof["checkpoint"] == checkpoint == old["checkpoint"]
        and old["code"] == READER
        and old["design"] == ref.DESIGN
        and old["verification"] == ref.PROOF
        and old["fixture"] == digest([x, y])
        and old["report"] == ref.summarize(old["observed"], old["measured"]),
        "unverified reference",
    )
    return old["observed"]["D"]


def counters(probe, cache):
    # Column order is emission order. No token values or predictions leave the trial.
    metrics = {}
    for phase in PHASES:
        rows = [row[phase] for row in probe.rows]
        if probe.mode == "phase":
            metrics[phase] = dict(
                zip(("cpu_ns", "wall_ns"), map(list, zip(*rows)), strict=True)
            )
        else:
            metrics[phase] = {name: [r[name] for r in rows] for name in rows[0]}
    data = dict(
        steps=metrics,
        totals={
            phase: {name: sum(v) for name, v in group.items()}
            for phase, group in metrics.items()
        },
    )
    if cache is not None and probe.mode == "cast":
        data["retained"] = dict(
            bytes=sum(t.untyped_storage().nbytes() for t in cache.copies.values()),
            views=len(cache.copies),
            hits=cache.hits,
        )
    return data


def trial(net, key, x, y, expected, mode=None):
    probe = Probe(net, mode) if mode else None
    gc.collect()
    with ref.calls(net, 2) as totals:
        start = ref.stamp()
        with request(net, key, probe) as adapter:
            session = Session(ref.Local(adapter, ref.PREFIX), x, horizon=65536)
            ready = ref.stamp()
            pre = totals.copy()
            it = session.teacher_forced(y)
            if probe is None:
                first = next(it)
                received = ref.stamp()
                rest = list(it)
            else:
                first = probe.step(it)
                received = ref.stamp()
                rest = [probe.step(it) for _ in y[1:]]
                check(next(it, None) is None, "extra step")
                bins = counters(probe, adapter.cache)
        end = ref.stamp()
    rows = [first] + rest
    check(
        [s.id for s in rows] == y
        and [s.position for s in rows]
        == list(range(ref.PREFIX, ref.PREFIX + ref.ACCEPT))
        and session.index.position == adapter.position == ref.PREFIX + ref.ACCEPT
        and totals["reader"] - pre["reader"] == 2
        and totals["query"] == 2 * totals["reader"]
        and pre["query"] == 2 * pre["reader"],
        "position or reader count",
    )
    observed = dict(
        active=sum(s.lexical for s in rows),
        accepted=len(rows),
        prefix=ref.PREFIX,
        lexical=len(x),
        signature=digest([astuple(s) for s in rows]),
        posterior_nll=math.fsum(s.nll.posterior for s in rows) / len(rows),
        prefill_queries=pre["query"],
        decode_queries=totals["query"] - pre["query"],
    )
    check(observed == expected, "reader D mismatch")
    if probe is not None:
        return bins
    cpu, wall = [
        ref.durations(t) for t in zip(start, ready, received, end, strict=True)
    ]
    return dict(key=key, cpu=cpu, wall=wall, signature=observed["signature"])


def summarize(measured, signature):
    paired = {}
    check(len(measured) == len(ORDERS), "incomplete orders")
    for trials, order in zip(measured, ORDERS, strict=True):
        check(
            "".join(t["key"] for t in trials) == order
            and all(t["signature"] == signature for t in trials),
            "trial drift",
        )
    for clock in ("cpu", "wall"):
        pairs = [
            {t["key"]: ref.fields(t[clock]) for t in trials} for trials in measured
        ]
        paired[clock] = {}
        for field in pairs[0]["U"]:
            ratios = [p["U"][field] / p["R"][field] for p in pairs]
            paired[clock][field] = dict(
                U_over_R=ratios, median=statistics.median(ratios)
            )
    return paired


def validate(phase, cast, n=ref.ACCEPT):
    check(set(phase) == set("UR") and set(cast) == set("UTR"), "incomplete probes")
    for pass_id, items in (("phase", phase), ("cast", cast)):
        for entry in items.values():
            check(
                set(entry["steps"]) == set(entry["totals"]) == set(PHASES),
                "missing phase",
            )
            for name, group in entry["steps"].items():
                want = (
                    {"cpu_ns", "wall_ns"}
                    if pass_id == "phase"
                    else {"copies", "bytes", "cpu_ns", "tied"}
                )
                check(
                    set(group) == want
                    and all(
                        len(values) == n
                        and all(type(v) is int and v >= 0 for v in values)
                        for values in group.values()
                    )
                    and entry["totals"][name] == {k: sum(v) for k, v in group.items()},
                    "bad counters",
                )
    # Native autocast support for views varies with Torch builds. Only
    # require the registered tied-slice contrast for U versus R.
    u, r = cast["U"], cast["R"]
    check(
        u["steps"]["vocabulary"]["tied"] == [1] * n
        and r["steps"]["vocabulary"]["tied"] == [1] + [0] * (n - 1)
        and r["retained"]["hits"] > 0
        and r["retained"]["bytes"] > 0
        and sum(t["bytes"] for t in r["totals"].values())
        < sum(t["bytes"] for t in u["totals"].values()),
        "no evidence of reduced parameter conversions",
    )


def collect(root):
    from decoder_checks import run

    x, y = ref.fixture()
    expected = reference(run.CK, x, y)
    net = run.model_for(root)

    def one(key, mode=None):
        value = trial(net, key, x, y, expected, mode)
        print(key, mode or "clean", "checked", file=sys.stderr, flush=True)
        return value

    for key in "UR":
        one(key)
    measured = [[one(key) for key in order] for order in ORDERS]
    ratios = summarize(measured, expected["signature"])
    phase = {key: one(key, "phase") for key in "UR"}
    cast = {key: one(key, "cast") for key in "UTR"}
    validate(phase, cast)
    return dict(
        checkpoint=run.CK,
        step=8954,
        arm="F2",
        device="cpu",
        threads=1,
        split="synthetic",
        seed=42,
        batch=1,
        fixture=digest([x, y]),
        observed=expected,
        reference=REFERENCE,
        design=DESIGN,
        launcher=LAUNCH,
        reader_cost=READER,
        code={f.name: file_hash(f) for f in sorted(HERE.glob("*.py"))},
        torch=str(torch.__version__),
        python=sys.version.split()[0],
        numpy=np.__version__,
        capability=torch.backends.cpu.get_cpu_capability(),
        measured=measured,
        paired=ratios,
        phase=phase,
        cast=cast,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    print(
        json.dumps(collect(parser.parse_args().root), sort_keys=True, allow_nan=False)
    )
