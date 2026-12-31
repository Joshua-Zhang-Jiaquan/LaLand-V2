"""Private, resumable row scoring for locked pre-consumption training diagnostics."""

import argparse
import base64
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from cued_gate import reader, lookup
from cycle_four_audit import gates
from donor_65 import run as parent
from donor_65.members import require, read, sha
from window_gain import digest
from . import analysis, inputs, score, roster

INPUTS = "016741a099a94898e0a766f4c3c7a30a0fa11ff06fe5bf4818c5e1642b2963d2"
HERE = Path(__file__).parent
FILES = ["bind.json"] + [f"pair-{i:03d}.json" for i in range(analysis.N)]
snapshot = bind(parent.archive.snapshot, FILES=FILES)


def encode(i, loss, flags, routes):
    require(
        type(i) is int and loss.dtype == np.float32 and flags.dtype == np.bool_,
        "wrong payload",
    )
    return dict(
        index=i,
        likelihood=base64.b64encode(loss.astype("<f4", copy=False).tobytes()).decode(
            "ascii"
        ),
        redirects=flags.tolist(),
        routes=digest(routes),
    )


def decode(i, record):
    require(
        set(record) == {"index", "likelihood", "redirects", "routes"}
        and type(record["routes"]) is str
        and len(record["routes"]) == 64
        and all(c in "0123456789abcdef" for c in record["routes"])
        and type(record["index"]) is int
        and record["index"] == i,
        "misplaced record",
    )
    values = np.frombuffer(
        base64.b64decode(record["likelihood"], validate=True), dtype="<f4"
    )
    flags = np.asarray(record["redirects"])
    require(
        values.size == 2 * 8 * 2 * 256
        and np.isfinite(values).all()
        and (values >= 0).all()
        and flags.shape == (2, 2, 8)
        and flags.dtype == np.bool_,
        "incorrect record",
    )
    return values.reshape(2, 8, 2, 256).astype(np.float64), flags, record["routes"]


def admit(root, reference):
    """Require the original decision and its independent chain, including 131K probes."""
    step = reference["step"]
    require(
        step in (8954, 10882) and set(reference["readers"]) == set(parent.window.ARMS),
        "wrong stage or readers",
    )
    target = None if step == 8954 else True
    require(
        all(
            r["reported_gate"] is target and not r["blocked"]
            for r in reference["readers"].values()
        ),
        "endpoint was not promoted",
    )
    if step == 8954:
        return {}
    registration = parent.window.TICKET
    ticket = gates.read(
        gates._file(root / "locks/iterative-v4", registration + ".json")
    )
    result = {}
    for arm in parent.window.ARMS:
        directory = root / "results" / ("iterative-v4-" + arm.lower() + "-s42")
        pin = None
        for cursor in (128, 8834, 10882):
            trial = gates.audit(
                directory, cursor, ticket=ticket, expected=registration, parent=pin
            )
            require(
                trial["arm"] == arm
                and trial["through"] == cursor
                and trial["passed"] is (None if cursor == 128 else True),
                "stage decision mismatch",
            )
            pin = trial["chain"]
        require(
            trial["gates"][-1]["step"] == step
            and trial["gates"][-1]["probe_131072"] is True,
            "missing 131K promotion evidence",
        )
        result[arm] = pin
    return result


def attach(root, pilot, step, profile, expected):
    require(
        type(step) is int and step in (8954, 10882) and step < roster.FIRST,
        "post-training access or different model",
    )
    reference = read(profile, expected)
    require(
        reference["step"] == step
        and reference["cap"] == 65536
        and reference["seed"] == 42
        and reference["ticket"] == parent.window.TICKET
        and (step != 8954 or expected == parent.PARENT),
        "unexpected endpoint",
    )
    pins = [reference["readers"][arm]["checkpoint"] for arm in parent.window.ARMS]
    require(
        parent.window.evaluate(root, step, pins) == reference
        and not any(r["blocked"] for r in reference["readers"].values()),
        "missing endpoint verification",
    )
    chains = admit(root, reference)
    metadata, docs, repeats = inputs.select(pilot)
    require(
        metadata == read(HERE / "inputs.json", INPUTS) and len(docs) == analysis.N,
        "cohort changed",
    )
    labels = [
        key
        for key in roster.DOMAINS
        for _ in range(metadata["by_domain"][key]["documents"])
    ]
    analysis.checked_layout(labels)
    chosen = {k: reference["readers"][k]["checkpoint"] for k in analysis.READERS}
    sources = digest(
        [
            sha(Path(f))
            for f in (
                __file__,
                analysis.__file__,
                gates.__file__,
                gates.dev.__file__,
                score.__file__,
                parent.score.__file__,
                reader.__file__,
                reader.base.__file__,
                lookup.__file__,
                score.classify.__code__.co_filename,
                score.scalar_choice.__code__.co_filename,
                parent.window.__file__,
                parent.fractions.__code__.co_filename,
                parent.archive.__file__,
                parent.intervention.__file__,
            )
        ]
    )
    header = dict(
        version="source-65-f2-f1-v1",
        split="training",
        not_before=roster.FIRST,
        seed=42,
        step=step,
        profile=expected,
        gate_chains=chains,
        inputs=INPUTS,
        checkpoints=chosen,
        reader=parent.custody.implementation(4),
        sources=sources,
        precision="cpu-bf16",
        numpy=str(np.__version__),
        torch=str(torch.__version__),
    )
    return header, docs, labels, repeats


def observe(root, private, header, docs, arm, chain, rows):
    offset = analysis.READERS.index(arm) * 55
    step = header["step"]
    path = (
        root
        / "results"
        / ("iterative-v4-" + arm.lower() + "-s42")
        / f"step-{step:06d}.pt"
    )
    net, identity = parent.load(path, header["checkpoints"][arm], 65536)
    require(
        identity["cycle"] == 4
        and identity["arm"] == arm
        and identity["step"] == step
        and identity["seed"] == 42
        and step < roster.FIRST,
        "wrong identity",
    )
    variant = reader.view(net)
    audit = set(np.cumsum([0, *analysis.SIZES[:-1]]) // 2)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for j in range(len(rows) - offset, 55):
            loss, flags, routes = score.pair(
                net, variant, docs[2 * j : 2 * j + 2], verify=j in audit
            )
            k = offset + j
            msg = encode(k, loss, flags, routes)
            decode(k, msg)
            dest = private / FILES[k + 1]
            parent.custody.emit(dest, msg)
            require(
                msg == parent.custody.consume(chain, dest),
                "private writes do not match",
            )
            rows.append(decode(k, msg))
            print(
                k + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )


def recover(root, pilot, private, step, profile, expected, receipt=None, replay=False):
    header, docs, labels, repeats = attach(root, pilot, step, profile, expected)
    if not replay:
        private.mkdir(exist_ok=True, parents=True, mode=0o700)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "fresh private directory required",
            )
            parent.custody.emit(private / "bind.json", header)
    cache, chain = snapshot(private, receipt, replay)
    require(cache[0] == header, "changed model or inputs")
    rows = [decode(i, item) for i, item in enumerate(cache[1:])]
    for n, arm in enumerate(analysis.READERS):
        if len(rows) < 55 * (n + 1):
            require(
                not replay and len(rows) >= n * 55, "incomplete archived observations"
            )
            observe(root, private, header, docs, arm, chain, rows)
            gc.collect()
    values, switches, routes = zip(*rows, strict=True)
    loss, flags = np.concatenate(values), np.concatenate(switches)
    require(
        len(rows) == 110
        and np.array_equal(flags[:110], flags[110:])
        and routes[:55] == routes[55:],
        "unpaired decisions",
    )
    scores = dict(zip(analysis.READERS, np.split(loss, 2), strict=True))
    report = dict(
        binding=header,
        receipt=chain.hexdigest(),
        address_digest=digest(routes[:55]),
        redirect_digest=digest(flags[:110].tolist()),
        redirects=dict(
            original=int(flags[:110, 0].sum()), swapped=int(flags[:110, 1].sum())
        ),
        results=analysis.panel(scores, labels, repeats),
    )
    return report, scores, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private", "profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(8954, 10882), required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    report, *_ = recover(**vars(parser.parse_args()))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
