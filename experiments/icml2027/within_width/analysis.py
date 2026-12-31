"""Authenticate one profile and endpoint. Only dev-STEP.json is read from each local run."""

from hashlib import sha256
import math
from pathlib import Path

import numpy as np

import boundary_snapshot as boundary
from boundary_snapshot.report import report
from restart_audit import file_hash
from restart_audit.payloads import folder
from wide_save._text import _IDENTITY, _scores
from width_checks import _parse
import window_gain as windows
from window_gain import ARMS, DRAWS, digest, require

from .metrics import LANGUAGES, compare

HERE = Path(__file__).resolve().parent
EVIDENCE = Path(windows.__file__).resolve().parent / "evidence"
TICKET = "8c8a47ad74b4774793579db94277efc160a8f7e95d2afef6a548078b6602a522"
ENDS = {s.end: s.start + 119 for s in boundary.cost.STAGES[1:]}


def _load(path, pin=None):
    boundary.signature(path)
    raw = path.read_bytes()
    key = sha256(raw).hexdigest()
    require(pin is None or key == pin, "development digest differs from public receipt")
    return _parse(raw), key


def _public(step, width, receipts):
    aggregate, key = _load(EVIDENCE / f"windows-{step}.json")
    implementation = digest(
        [file_hash(EVIDENCE.parent / k) for k in ("DESIGN.md", "__init__.py", "__main__.py")]
    )
    readers = aggregate["readers"]
    require(
        aggregate["version"] == "cycle-four-window-gain-v1"
        and aggregate["implementation"] == implementation
        and aggregate["split"] == "development"
        and aggregate["ticket"] == TICKET
        and aggregate["seed"] == 42
        and aggregate["step"] == step
        and aggregate["cap"] == width
        and aggregate["positions"] == boundary.positions(step)
        and set(readers) == set(ARMS)
        and len({r["checkpoint"] for r in readers.values()}) == 4
        and len({r["corpus"] for r in readers.values()}) == 1,
        "wrong window study or reader inventory",
    )
    pins = {}
    for arm in ARMS:
        r = readers[arm]
        d = receipts[arm, step]
        require(
            (d["arm"], d["step"], d["width"]) == (arm, step, width)
            and r["checkpoint"] == d["checkpoint"]
            and r["reported_gate"] is d["reported_gate"]
            and r["blocked"] == (step if d["reported_gate"] is False else None)
            and boundary.pin(r["corpus"])
            and boundary.pin(r["evidence"]),
            "reader disagrees with boundary",
        )
        # Bind the published file bytes to the record already checked by report().
        public, raw = _load(boundary.HERE / "evidence" / f"{arm}-{step}.json")
        require(digest(public) == digest(d), "changed boundary receipt")
        pins[arm] = dict(
            boundary=raw, checkpoint=d["checkpoint"], development=d["sidecars"]["development"]
        )
    return aggregate, dict(window_gain=key, readers=pins)


def _validate_scores(packet, d):
    expected = dict(_IDENTITY, retrieve=True, span=d["width"])
    require(
        digest({k: packet[k] for k in expected}) == digest(expected)
        and packet.get("promotion") is d["reported_gate"]
        and packet["hours"] == d["cumulative_trainer_gpu_hours"]
        and packet["causal"] == packet["metrics"]["long"]["nll"] == d["development_nll"]
        and packet["first"] == packet["metrics"]["long"]["first"]
        and packet.get("denoise") is None
        and set(packet["domains"]) == set(windows.STRATA)
        and len(packet["rows"]) == 256
        and len(packet["constructed"]) == len(packet["trials"]) == 40,
        "wrong development report, clock or endpoint",
    )
    _scores(packet["rows"], packet["metrics"])
    for lang in windows.STRATA:
        score = packet["domains"][lang]
        _scores([r for r in packet["rows"] if r["domain"] == lang], score)
        if lang in LANGUAGES:
            _scores([r for r in packet["constructed"] if r["domain"] == lang], score["constructed"])
            trials = [r for r in packet["trials"] if r["domain"] == lang]
            require(
                len(trials) == 20
                and all(score[k] == sum(r[k] for r in trials) for k in windows.TRIALS)
                and score["net"] == score["exact"] - score["removed"]
                and score["min_gap"] == min(r["gap"] for r in trials),
                "wrong control totals",
            )
    require(
        all(
            r["hit"] <= r["shortlist_hit"] <= r["candidate_hit"]
            and (d["width"] != 524288 or r["gap"] > 262144)
            for r in packet["trials"]
        ),
        "wrong retrieval path or evidence gap",
    )


def _match(observed, expected):
    # The benchmark may have used a different BLAS kernel to sum a bootstrap draw.
    if type(observed) is float:
        return type(expected) is float and math.isclose(
            observed, expected, rel_tol=1e-12, abs_tol=1e-12
        )
    if type(observed) is not type(expected):
        return False
    if type(observed) is dict:
        return observed.keys() == expected.keys() and all(
            _match(v, expected[k]) for k, v in observed.items()
        )
    if type(observed) is list:
        return len(observed) == len(expected) and all(
            _match(x, y) for x, y in zip(observed, expected)
        )
    return observed == expected


def _read(root, step, width, receipts, public):
    packets = {}
    for a in ARMS:
        d = receipts[a, step]
        out = folder(root, a).absolute()
        require(out.resolve(strict=True) == out, "redirected development directory")
        packets[a], _ = _load(out / f"dev-{step}.json", d["sidecars"]["development"])
        _validate_scores(packets[a], d)
    # Reproduce all public counts and estimates, including the ordinary 16K panel.
    require(
        _match(windows.analyze(packets, width), public["results"]),
        "window totals or identities changed",
    )
    return packets


def evaluate(root: Path, step: int):
    """Return only public summaries and commitments after matching both stops."""
    require(type(step) is int and step in ENDS, "unregistered stage endpoint")
    profile = ENDS[step]
    width = boundary.STOPS[step][1].width
    receipts = report()
    require(
        all((arm, n) in receipts for arm in ARMS for n in (profile, step)),
        "missing boundary receipt",
    )
    before, source_a = _public(profile, width, receipts)
    after, source_b = _public(step, width, receipts)
    for arm in ARMS:
        old, new = (receipts[arm, n] for n in (profile, step))
        require(
            new["previous"] == profile
            and new["previous_checkpoint"] == old["checkpoint"]
            and all(new["sidecars"][k] == old["sidecars"][k] for k in ("profile", "replay"))
            and before["readers"][arm]["profile"] == after["readers"][arm]["profile"],
            "changed width profile or replay",
        )
    cases = {k: before["results"][k]["cases"] for k in ("constructed", "injected", "ordinary")}
    require(
        all(after["results"][k]["cases"] == v for k, v in cases.items()),
        "panel changed across time",
    )
    initial = _read(root, profile, width, receipts, before)
    final = _read(root, step, width, receipts, after)
    source = digest(
        [
            file_hash(HERE / name)
            for name in ("__init__.py", "__main__.py", "analysis.py", "metrics.py")
        ]
    )
    return dict(
        version="cycle-four-within-width-v1",
        split="development",
        exploratory=True,
        profile=profile,
        step=step,
        cap=width,
        updates=step - profile,
        additional_positions=boundary.positions(step) - boundary.positions(profile),
        training_seed=42,
        bootstrap=dict(
            generator="PCG64",
            seed=42,
            draws=DRAWS,
            languages={d: 20 for d in LANGUAGES},
            unit="document",
            interval="paired percentile 95%",
        ),
        documents_per_panel=40,
        targets_per_language_document=256,
        units=dict(
            nll="nats per token",
            gain="4K NLL minus full NLL",
            revision="fraction",
            orientation="positive change favors improvement and positive contrast favors left",
        ),
        cases=cases,
        sources=dict(profile=source_a, end=source_b),
        implementation=source,
        numpy=str(np.__version__),
        results=compare(initial, final),
    )
