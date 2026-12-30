"""Private streaming commitment index. No file I/O, launcher, answer loader or public output."""

from copy import deepcopy
from hashlib import sha256

from claim_audit import cost, protocol
from claim_audit.distance import check_outputs
from data import check
from evaluation.long_context import digest, is_hash
from . import distance, serving
from .plan import check_plan


def check_memory(plan, cp, key, routing, prediction, scores):
    """Bind the full first-token distribution to its exact model, prefix and route."""
    check(cp in plan["routes"] and key in plan["memory"], "unexpected memory cell")
    row = plan["memory"][key]
    spec = {k: v for k, v in row.items() if k not in ("gap", "latest_gap", "prompt")}
    distance.validate_blind(routing, prediction, scores, spec=spec)
    check(
        routing["region_metric"] == plan["routes"][cp]
        and prediction["prompt"] == row["prompt"]
        and all(routing[k] == v for k, v in row.items()),
        "different prompt or route",
    )
    buf = scores.detach().numpy().astype("<f4", copy=False).tobytes()
    return digest(
        dict(
            checkpoint=cp,
            source=key,
            routing=routing,
            prediction=prediction,
            format="log-probabilities-le-f32",
            width=scores.numel(),
            values=sha256(buf).hexdigest(),
        )
    )


def check_serving(plan, cp, key, cell, generated):
    check(cp in plan["grids"] and key in plan["grids"][cp], "unexpected serving cell")
    serving.validate_blind(cell, generated, checkpoint=cp, spec=plan["grids"][cp][key])
    cost._hardware(cell["hardware"], plan)
    return digest(dict(checkpoint=cp, workload=key, cell=cell, generated=generated))


class Collector:
    """Index exactly one result per checkpoint and request, across both comparison bases.

    The operator must retain all raw records in a separate restricted archive. This
    in-memory collector retains only hash entries plus the two audit witness maps.
    """

    def __init__(self, plan, *, pinned, started_at):
        self._plan = check_plan(plan, pinned)
        check(
            protocol.utc(self._plan["sealed_at"]) < protocol.utc(started_at), "start precedes seal"
        )
        self._pinned = pinned
        self._start = started_at
        self._closed = False
        self._memory = {cp: {} for cp in self._plan["routes"]}
        self._serving = {cp: {} for cp in self._plan["grids"]}
        self._far = {cp: {} for cp in self._memory}
        self._outputs = {cp: {} for cp in self._serving}

    def add_memory(self, cp, source, routing, prediction, log_probs):
        check(
            not self._closed and cp in self._memory and source not in self._memory[cp],
            "unexpected, late or duplicate memory record",
        )
        item = check_memory(self._plan, cp, source, routing, prediction, log_probs)
        self._memory[cp][source] = item
        if source in self._plan["far"]:
            self._far[cp][source] = deepcopy(prediction)
        return item

    def add_serving(self, cp, workload, cell, output):
        check(
            not self._closed and cp in self._serving and workload not in self._serving[cp],
            "unexpected, late or duplicate serving record",
        )
        item = check_serving(self._plan, cp, workload, cell, output)
        self._serving[cp][workload] = item
        self._outputs[cp][workload] = deepcopy(output)
        return item

    def close(self, *, completed_at):
        check(not self._closed, "already closed")
        check_plan(self._plan, self._pinned)
        witness = dict(far=self._far, serving=self._outputs)
        record = dict(
            plan=self._pinned,
            started_at=self._start,
            completed_at=completed_at,
            memory=self._memory,
            serving=self._serving,
            outputs_sha256=digest(witness),
        )
        _structure(self._plan, record, witness)
        self._closed = True
        return deepcopy(record), deepcopy(witness)


def _structure(plan, record, witness):
    protocol.keys(
        record, ("plan", "started_at", "completed_at", "memory", "serving", "outputs_sha256")
    )
    check(
        protocol.utc(plan["sealed_at"])
        < protocol.utc(record["started_at"])
        < protocol.utc(record["completed_at"]),
        "invalid capture times",
    )
    protocol.keys(witness, ("serving", "far"))
    check(digest(witness) == record["outputs_sha256"], "blind witness changed")
    protocol.keys(record["memory"], plan["routes"])
    protocol.keys(record["serving"], plan["grids"])
    protocol.keys(witness["serving"], plan["grids"])
    expected = {s: plan["memory"][s] for s in plan["far"]}
    check_outputs({cp: expected for cp in plan["routes"]}, witness["far"])
    for grid in record["memory"].values():
        protocol.keys(grid, plan["memory"])
        check(all(is_hash(h) for h in grid.values()), "invalid memory file commitment")
    for cp, workloads in plan["grids"].items():
        grid = record["serving"][cp]
        protocol.keys(grid, workloads)
        protocol.keys(witness["serving"][cp], workloads)
        for key, spec in workloads.items():
            rows = witness["serving"][cp][key]
            check(
                is_hash(grid[key]) and type(rows) is list and len(rows) == spec["batch"],
                "wrong serving witness",
            )
            for row in rows:
                protocol.tokens(row, protocol.LIMIT)


def verify_archive(plan, record, witness, *, pinned, frozen, reader):
    """Independent replay before grading. The external reviewer supplies a trusted reader.

    Load each record once. No target handle is requested here. Require a distinct
    authenticated freeze and separate access policy before the reviewer obtains keys.
    """
    try:
        plan = check_plan(plan, pinned)
        check(record["plan"] == pinned and digest(record) == frozen, "unverified archive")
        _structure(plan, record, witness)
        for cp, entries in record["memory"].items():
            for s, h in entries.items():
                routing, pred, scores = reader("memory", cp, s)
                check(
                    h == check_memory(plan, cp, s, routing, pred, scores), "different memory trace"
                )
                if s in plan["far"]:
                    check(pred == witness["far"][cp][s], "different far prediction")
                del scores
        for cp, entries in record["serving"].items():
            for w, h in entries.items():
                cell, output = reader("serving", cp, w)
                check(
                    h == check_serving(plan, cp, w, cell, output)
                    and output == witness["serving"][cp][w],
                    "different serving trace",
                )
        check(
            digest(record) == frozen and digest(witness) == record["outputs_sha256"],
            "archive changed during read",
        )
        return record["outputs_sha256"]
    except Exception:
        pass
    # Internal exceptions can contain private IDs or paths.
    raise ValueError("blind archive verification failed")


def link_review(plan, record, *, pinned, frozen, intent, pins, packet):
    """Match the private capture to an independently accepted review.

    Run after verify_archive and claim_audit.review, using the same external
    commitments. This check consumes no targets or raw predictions. It does
    not reproduce the paired review or independently grade the entire panel.
    """
    from confirmation import contract
    from confirmation.review import evidence_id
    from evaluation import decision
    from .plan import prepare

    try:
        check_plan(plan, pinned)
        protocol.preflight(intent, **pins)
        receipt = pins["receipt"]
        check(
            record["plan"] == pinned
            and digest(record) == frozen
            and all(
                record[k] == receipt[k] for k in ("started_at", "completed_at", "outputs_sha256")
            ),
            "capture receipt mismatch",
        )
        comparisons = packet["comparisons"]
        check(
            evidence_id(pins["expected"], comparisons, packet["histories"], packet["timings"])
            == receipt["evidence"],
            "changed paired evidence",
        )
        lock = pins["lock"]
        contract.verify_panels(comparisons, lock, inventory=packet["inventory"])
        roster = {"efficient": {}}
        for basis in decision.BASES:
            pairs = comparisons[basis]
            group = {}
            for pair in pairs:
                key = str(pair["seed"])
                check(key not in group, "duplicate pair")
                group[key] = {}
                for role in contract.ROLES:
                    arm = pair[role]
                    cp = arm["checkpoint"]
                    check(cp == arm["training"]["checkpoint"], "different training checkpoint")
                    group[key][role] = cp
            roster[basis] = group
        if lock["serving"]["efficient"] != lock["control"]:
            roster["efficient"] = {
                seed: cells["efficient_training"]["checkpoint"]
                for seed, cells in packet["timings"].items()
            }
        prompts = {
            row["source"]: row["prompt"]
            for row in comparisons["positions"][0]["candidate"]["memory"]
        }
        rebuilt = prepare(
            intent,
            inventory=packet["inventory"],
            prompt_digests=prompts,
            roster=roster,
            **{k: v for k, v in pins.items() if k not in ("receipt", "audited")},
        )
        check(digest(rebuilt) == pinned, "different capture roster or assignment")
        return digest(dict(plan=pinned, archive=frozen, receipt=pins["audited"]))
    except Exception:
        pass
    raise ValueError("capture and review do not match")
