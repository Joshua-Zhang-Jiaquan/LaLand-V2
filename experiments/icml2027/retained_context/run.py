"""Authenticate the repeated 16K panel and separate context gains from model progress."""

import argparse
import json
from pathlib import Path

import numpy as np

from donor_65.members import read, sha
from restart_audit import OBSERVED
from cycle_four_audit import gates
from window_gain.__main__ import TICKET
from window_gain import ARMS, cases, digest, require, progression as source
from . import FIRST, ANCHOR, STOP, END, WIDTH, METRICS, compare, measure, times

HERE = Path(__file__).resolve().parent
ROOT = source.ROOT / "evidence"


GATE_RECEIPT = "b483ef8ce31d5b3b039aec57580d87316c8e40671fc4c14617fe240cda87ee48"


def chain(root, through):
    """Bind the canonical panel to the original successful 16K gate."""
    pinned = read(HERE / "anchors.json", GATE_RECEIPT)
    ticket = gates.read(gates._file(root / "locks/iterative-v4", TICKET + ".json"))
    out = {}
    for arm in ARMS:
        folder = root / "results" / ("iterative-v4-" + arm.lower() + "-s42")
        pin = None
        for n in (128, FIRST, END):
            if n > through:
                break
            check = gates.audit(folder, n, ticket=ticket, expected=TICKET, parent=pin)
            require(
                check["arm"] == arm
                and check["through"] == n
                and check["passed"] is (None if n == 128 else True),
                "unconfirmed earlier decision",
            )
            if n == FIRST:
                require(check == pinned[arm], "canonical anchor chain changed")
            if n == END:
                require(
                    check["gates"][-1]["probe_131072"] is True,
                    "missing endpoint decision",
                )
            pin = check["chain"]
        out[arm] = pin
    return out


def ids(rows):
    stamp = cases(rows, "rows", WIDTH)
    require(len({r["source"] for r in rows}) == 256, "repeated document")
    return stamp


def endpoint(root, step, arm, report):
    """Full-window and profile reports include the profiler in their evidence binding."""
    folder = root / "results" / ("iterative-v4-" + arm.lower() + "-s42")
    with (folder / "training.jsonl").open() as f:
        for i in range(1, step + 1):
            line = next(f)
    row = json.loads(line)
    m = source.file(folder / f"step-{step:06d}.json")
    r = source.file(folder / f"dev-{step}.json")
    profile = source.file(folder / "profile-65536.json")
    link = report["readers"][arm]
    require(
        row["step"] == step == m["step"] == report["step"]
        and row["tokens"] == m["tokens"] == source.positions(step)
        and row["dev"] == r["causal"]
        and m["seed"] == 42
        and m["recipe"]["arm"] == arm
        and m["recipe"]["cycle"] == 4
        and m["sha256"] == link["checkpoint"]
        and r["span"] == WIDTH
        and m["hours"] == row["hours"] == r["hours"]
        and not m.get("blocked")
        and digest([row, m, r, profile]) == link["evidence"]
        and (step == ANCHOR or link["reported_gate"] is True),
        "different endpoint",
    )
    return r, m


def arm_data(root, arm, steps, reports):
    folder = root / "results" / ("iterative-v4-" + arm.lower() + "-s42")
    profile, meta = endpoint(root, ANCHOR, arm, reports[ANCHOR])
    first = source.file(folder / f"canonical-{FIRST}.json")
    ordinary = source.file(folder / f"dev-{FIRST}.json")
    anchor = source.file(folder / f"step-{FIRST:06d}.json")
    require(
        digest(first) == ordinary["canonical_sha256"]
        and first["span"] == 16384
        and anchor["step"] == FIRST
        and anchor["tokens"] == source.positions(ANCHOR) - (ANCHOR - FIRST) * 1048576
        and all(
            meta[k] == anchor[k]
            for k in (
                "source",
                "release_sha256",
                "recipe",
                "config",
                "seed",
                "world",
                "inventory",
                "long_dev",
            )
        )
        and not anchor.get("blocked")
        and first["split"] == profile["split"] == "development",
        "missing or different canonical report",
    )
    stamp = ids(first["rows"])
    raw = {}
    for n in steps:
        if n == FIRST:
            rows = first["rows"]
        elif n == ANCHOR:
            rows = profile["rows"]
        elif n == END:
            report, _ = endpoint(root, n, arm, reports[n])
            require(report["split"] == "development", "wrong endpoint split")
            rows = report["rows"]
        else:
            link, _, rows = source.audit(root, n, arm, reports[ANCHOR])
            require(link == reports[n]["readers"][arm], "intermediate binding")
        require(ids(rows) == stamp, "different repeated inputs")
        raw[n] = {k: measure(rows, k) for k in METRICS}
    matrix = {k: np.stack([raw[n][k] for n in steps]) for k in METRICS}
    return matrix, stamp, digest([anchor, ordinary["canonical_sha256"]])


def verify(data, steps, reports, out):
    for i, n in enumerate(steps):
        if n in (FIRST, ANCHOR, END):
            continue
        saved = reports[n]["contrasts"]
        for arm in ARMS:
            measured = data[arm]["nll"][i, ..., 0]
            match = saved[arm + "_context"]
            mean = (measured[..., 0] - measured[..., 1]).mean()
            require(abs(mean - match["mean"]) < 1e-12, "previous context gain changed")
            if n == steps[-1]:
                row = out["metric"]["nll"]["all"][arm]["final_context"]
                require(
                    np.allclose(row["ci95"], match["ci95"], rtol=0, atol=1e-12),
                    "published interval drift",
                )


def run(root, through, pin):
    steps = times(through)
    verification = chain(root, through)
    reports = {}
    hashes = {}
    for n in steps[1:]:
        kind = "windows" if n in (ANCHOR, END) else "ordinary"
        file = ROOT / f"{kind}-{n}.json"
        expected = {ANCHOR: source.BASE, STOP: OBSERVED, through: pin}.get(n)
        if n == STOP:
            require(expected == OBSERVED, "unexpected stop receipt")
        hashes[str(n)] = sha(file)
        saved = read(file, expected or hashes[str(n)])
        require(
            saved["step"] == n
            and saved["seed"] == 42
            and saved["split"] == "development"
            and set(saved["readers"]) == set(ARMS),
            "wrong development horizon",
        )
        reports[n] = saved
    data = {}
    bindings = {}
    ordered = set()
    for arm in ARMS:
        data[arm], stamp, bindings[arm] = arm_data(root, arm, steps, reports)
        ordered.add(stamp)
    require(len(ordered) == 1, "models scored different data")
    out = compare(data, steps)
    verify(data, steps, reports, out)
    return dict(
        version="retained-context-v1",
        split="development",
        documents=256,
        targets=65536,
        short=4096,
        long=16384,
        training=WIDTH,
        steps=list(steps),
        additional_positions=(through - FIRST) * 1048576,
        order=next(iter(ordered)),
        canonical=bindings,
        gate_receipt=GATE_RECEIPT,
        gates=verification,
        inputs=hashes,
        code=digest(
            [
                sha(Path(f))
                for f in (
                    __file__,
                    HERE / "__init__.py",
                    HERE / "DESIGN.md",
                    source.__file__,
                    gates.__file__,
                    digest.__code__.co_filename,
                )
            ]
        ),
        results=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--through", type=int, choices=(STOP, END), required=True)
    p.add_argument("--pin", required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
