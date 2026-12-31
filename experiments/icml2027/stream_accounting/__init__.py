"""Read-only comparison of the second accepted update at two cycle-four widths."""

import hashlib
import json
import math
import re
from collections import Counter
from itertools import islice

from efficiency_v4.cost import CARDS, ROLES, STAGES, check

FIELDS = {
    "calls", "matrix_flops", "scalar_flops_estimate", "nonlinear_calls",
    "unmodeled_float_outputs", "fused_attention_rectangle_flops",
    "fused_causal_savings_estimate",
}
PHASES = {"inputs", "forward", "backward", "backward_grad_enabled", "clip", "optimizer"}
LOSSES = {"denoise", "answers", "router", "state_loss", "objective", "grad"}
POLICY = [12, 1024, 65]


def _positive(x):
    return type(x) in (float, int) and 0 < x < math.inf


def _counts(record):
    check(
        record.keys() <= FIELDS and record.get("calls", 0) > 0
        and all(type(v) is int and v >= 0 for v in record.values()),
        "invalid counter",
    )
    return record


def _reduce(trace, positions):
    """Rebuild all seven fields before selecting only ATen dispatches and matrix work."""
    check(trace["operators"].keys() == trace["phases"].keys() == PHASES, "wrong phases")
    phases, total, aten = {}, Counter(), 0
    for name, operators in trace["operators"].items():
        counts, calls = Counter(), 0
        for op, fields in operators.items():
            counts.update(_counts(fields))
            if op.startswith("aten."):
                calls += fields["calls"]
            else:
                check(op.startswith(("profiler.", "c10d.", "AdamW.")), "unknown dispatch")
        check(dict(counts) == _counts(trace["phases"][name]), "phase disagreement")
        total.update(counts)
        aten += calls
        phases[name] = dict(
            matrix_flops_per_position=counts["matrix_flops"] / positions,
            aten_calls_per_position=calls / positions,
        )
    workers = trace["workers"]
    check(
        {k: total[k] for k in FIELDS} == _counts(trace["total"])
        and [w["rank"] for w in workers] == list(range(CARDS))
        and all(type(w["matrix_flops"]) is int and w["matrix_flops"] > 0 for w in workers)
        and sum(w["matrix_flops"] for w in workers) == total["matrix_flops"]
        and aten > 0,
        "rank or operator total disagreement",
    )
    return dict(
        phases=phases,
        matrix_flops_per_position=total["matrix_flops"] / positions,
        aten_calls_per_position=aten / positions,
        unmodeled_float_outputs_per_position=total["unmodeled_float_outputs"] / positions,
    )


def _receipt(proof, raw, step):
    check(
        proof["step"] == step and len(proof["checks"]) == CARDS
        and proof["execution_sha256"] == hashlib.sha256(raw).hexdigest(),
        "bad execution commitment",
    )
    for rank in proof["checks"]:
        errors = rank["loss_differences"]
        # Absolute tolerance alone suffices on these samples. The relative
        # criterion cannot be reconstructed from extrema in the receipt.
        check(
            type(rank["values"]) is int and rank["values"] == 11_523
            and errors.keys() == LOSSES
            and all(type(x) in (int, float) and 0 <= x <= 1e-5
                    for x in (rank["max_abs"], *errors.values())),
            "unverified replay sample",
        )


def _sample(folder, role, index, row, proofs):
    stage = STAGES[index]
    step, width, batch = stage.start + 1, stage.width, stage.batch
    n = width * batch
    tokens = sum(s.positions(step) for s in STAGES[:index + 1])
    pin = json.loads((folder / f"step-{step:06d}.json").read_bytes())
    raw = (folder / f"execution-{width}.json").read_bytes()
    proof = json.loads((folder / f"replay-{width}.json").read_bytes())
    _receipt(proof, raw, step)
    proofs[str(index)] = proof
    trace = json.loads(raw)
    recipe, config = pin["recipe"], pin["config"]
    check(
        recipe["id"] == folder.name and recipe["cycle"] == 4 and recipe["arm"] == role
        and recipe["seed"] == pin["seed"] == 42 and recipe["model"] == "research"
        and recipe["policy"] == POLICY and recipe["stream"] == {}
        and recipe["architecture"]["size"] == "200m" and config["alignment"] is True
        and all(
            arch["hierarchy"] is role.startswith("H") and arch["rounds"] == int(role[1])
            and arch["decoder"] == "ar" and arch["correction"] == "surviving"
            for arch in (recipe["architecture"], config)
        )
        and pin["replays"] == proofs
        and all(re.fullmatch("[0-9a-f]{64}", pin[k]) for k in ("source", "release_sha256")),
        "wrong arm, recipe or metadata commitments",
    )
    check(
        trace["version"] == "icml2027-execution-v2"
        and trace["world"] == pin["world"] == CARDS
        and trace["step"] == pin["step"] == row["step"] == step
        and trace["width"] == row["width"] == width
        and trace["batch"] == row["batch"] == batch
        and trace["positions"] == n and pin["tokens"] == row["tokens"] == tokens
        and row["stage"] == index and row["packed"] == (POLICY if index == 0 else None),
        "wrong update or denominator",
    )
    seconds = trace["replay_seconds"]
    check(
        _positive(seconds) and _positive(trace["instrumented_seconds"])
        and _positive(pin["hours"]) and pin["hours"] == row["hours"]
        and seconds == row["seconds"] and math.isclose(row["throughput"], n / seconds),
        "replay clock disagreement",
    )
    result = dict(
        step=step, global_batch=batch, positions=n, execution_sha256=proof["execution_sha256"],
        replay_positions_per_second=n / seconds,
        replay_us_per_position=1e6 * seconds / n,
        instrumented_to_replay_ratio=trace["instrumented_seconds"] / seconds,
        **_reduce(trace, n),
    )
    return pin, result


def _compare(a, b):
    metrics = ("matrix_flops_per_position", "aten_calls_per_position")
    return dict(
        ratio_65536_over_16384={
            key: b[key] / a[key]
            for key in (*metrics, "replay_us_per_position", "replay_positions_per_second")
        },
        delta_65536_minus_16384={
            phase: {k: b["phases"][phase][k] - a["phases"][phase][k] for k in metrics}
            for phase in sorted(PHASES)
        },
    )


def report(root):
    roles, identities = {}, set()
    for role in ROLES:
        folder = root / f"iterative-v4-{role.lower()}-s42"
        proofs, samples, pins = {}, {}, []
        steps = [stage.start + 1 for stage in STAGES[:2]]
        with (folder / "training.jsonl").open("rb") as stream:
            rows = [
                json.loads(line)
                for i, line in enumerate(islice(stream, steps[-1]), 1) if i in steps
            ]
        check(len(rows) == len(steps), "missing replay row")
        for index, row in enumerate(rows):
            pin, sample = _sample(folder, role, index, row, proofs)
            samples[str(STAGES[index].width)] = sample
            pins.append(pin)
            identities.add((pin["source"], pin["release_sha256"]))
        check(
            all(pins[0][k] == pins[1][k] for k in ("recipe", "config"))
            and pins[0]["hours"] < pins[1]["hours"],
            "run changed between widths",
        )
        roles[role] = dict(samples=samples, **_compare(*samples.values()))
    check(len(identities) == 1, "mixed source or release")
    source, release = identities.pop()
    return dict(
        version=1, source=source, release_sha256=release, world=CARDS, seed=42, arms=roles,
        scope="One replay per width. Global physical positions. Packed to streamed.",
        limits="Trace counts are logical work. Replay rates are synchronized warmup updates. "
               "No steady throughput, billing, kernel utilization or phase time attribution.",
    )
