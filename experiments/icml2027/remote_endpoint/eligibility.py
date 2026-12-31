"""Eligibility and strictly matched crop identities. No model or new split access."""

import json

import numpy as np

import boundary_snapshot as boundary
from cycle_four_audit import gates
from donor_65 import run as old
from donor_65.members import require, sha, read
from window_gain import cases, digest
from window_gain import __main__ as window

from . import LONG, SHORT, STAGES, STEPS, SCORED, SAMPLES, geometry


def validated(decision, n):
    """The first hardware stop has no development decision."""
    require(
        type(n) is int
        and n in STEPS
        and decision["arm"] == "F2"
        and decision["through"] == n
        and decision["passed"] is (None if n == 128 else True)
        and gates.is_hash(decision["chain"]),
        "wrong or blocked F2 chain",
    )
    widths = (16384, 65536, 131072, 262144, 524288)
    required = STEPS[1 : STEPS.index(n) + 1]
    require(len(decision["gates"]) == len(required), "incomplete decisions")
    for i, (row, step) in enumerate(zip(decision["gates"], required, strict=True)):
        require(
            row["step"] == step
            and row["width"] == widths[i]
            and row["primary"] is True
            and row["passed"] is True
            and row["probe_131072"] is (True if step in (10882, 11650) else None),
            "missing development or additional probe",
        )
    return decision["chain"]


def boundary_checks(s, row, checkpoint):
    require(
        type(s) is int
        and s in STAGES
        and s == row["step"]
        and row["width"] == STAGES[s]
        and row["arm"] == "F2"
        and row["seed"] == 42
        and row["reported_gate"] is True
        and row["positions"] == boundary.positions(s)
        and gates.is_hash(row["checkpoint"])
        and (
            s != 11778
            or (row["checkpoint"] == checkpoint and row["positions"] == 10**10)
        ),
        "invalid F2 boundary",
    )


def stages(root, pins, checkpoint, chain):
    require(
        len(pins) == 2
        and len(set(pins)) == 2
        and all(map(gates.is_hash, (*pins, checkpoint, chain))),
        "supply independent endpoint commitments",
    )
    ticket = window.read(
        window._file(root / "locks" / window.campaign.VERSION, window.TICKET + ".json")
    )
    require(
        window.commitment(ticket) == window.TICKET
        and ticket["panel"] == window.layout.PANEL
        and ticket["version"] == window.campaign.VERSION,
        "unrecognized development registration",
    )
    folder = root / "results" / "iterative-v4-f2-s42"
    history = []
    for n in STEPS:
        decision = gates.audit(
            folder,
            n,
            ticket=ticket,
            expected=window.TICKET,
            parent=history[-1] if history else None,
        )
        history.append(validated(decision, n))
    require(
        history[-1] == chain and len(set(history)) == len(history),
        "unwitnessed decision",
    )
    cohorts = {}
    summary = {}
    for s, pin in zip(STAGES, pins, strict=True):
        public = read(boundary.HERE / "evidence" / f"F2-{s}.json", pin)
        boundary_checks(s, public, checkpoint)
        side = public["sidecars"]
        paths = {
            "current": f"step-{s:06d}.json",
            "development": f"dev-{s}.json",
            "profile": f"profile-{STAGES[s]}.json",
            "replay": f"replay-{STAGES[s]}.json",
        }
        if s == 11650:
            paths["extra"] = f"gate-131072-{s}.json"
        for key, filename in paths.items():
            require(sha(gates._file(folder, filename)) == side[key], "changed sidecar")
        meta, report = window.take(root, "F2", s, ticket, public["checkpoint"])
        require(
            meta["checkpoint"] == public["checkpoint"]
            and not meta["blocked"]
            and meta["reported_gate"] is True
            and report["split"] == "development"
            and report["span"] == STAGES[s]
            and report["retrieve"] is True
            and report["causal"] == public["development_nll"],
            "development anchor mismatch",
        )
        cohorts[s] = report["constructed"]
        summary[str(s)] = dict(
            boundary=pin,
            evidence=meta["evidence"],
            cases=cases(cohorts[s], "constructed", STAGES[s]),
        )
    return cohorts, dict(stages=summary, chains=history, profile=window.TICKET)


def reconcile(row, raw, crop, lengths):
    # The earlier checkpoint verifies only the identity of this crop.
    require(
        row["span"] == crop
        and row["source"] == old.dev._digest(raw[-crop:])
        and row["suffix"] == old.dev._digest(raw[-SCORED:])
        and row["tokens"] == SCORED
        and row["bytes"] == old.dev.byte_count(raw[-SCORED:], lengths),
        "wrong continuation or crop",
    )


def bind_inputs(pilot, cohorts):
    _, _, groups, _ = old.members.inventory(pilot)
    require(
        old.members.summary(pilot)
        == json.loads((old.DIR / "coverage.json").read_bytes())
        and len(groups) == 2
        and len(groups[0]) == len(groups[1]) == 20,
        "unrecognized panel membership",
    )
    packet = old.Bundle(pilot / "long-dev")
    lengths = old.dev.byte_lengths(pilot.parent / "hl-next16/raw/tokenizer.json")
    docs = []
    anchors = []
    for i, idx in enumerate(groups[0] + groups[1]):
        raw = packet.x[idx]
        require(
            raw.shape == (LONG,)
            and raw.dtype.kind in "iu"
            and 0 <= int(raw.min()) <= int(raw.max()) < 248070,
            "invalid development input",
        )
        for step, crop in STAGES.items():
            reconcile(cohorts[step][i], raw, crop, lengths)
        docs.append(np.ascontiguousarray(raw, dtype="<u4").tobytes())
        anchors.append(cohorts[11778][i]["long"]["nll"])
    refs = np.asarray(anchors, dtype=np.float64)
    require(
        len(docs) == SAMPLES
        and refs.shape == (SAMPLES,)
        and np.isfinite(refs).all()
        and refs.min() >= 0,
        "bad development anchor",
    )
    return docs, refs


def inputs(root, pilot, pins, checkpoint, chain):
    schedule = geometry()
    cohorts, evidence = stages(root, pins, checkpoint, chain)
    docs, refs = bind_inputs(pilot, cohorts)
    return dict(schedule=schedule, approval=evidence, checkpoint=checkpoint), docs, refs
