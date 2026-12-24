"""Extension-specific replay. The 4K H/L pilot never inherits V2's A–E proofs."""

import json
from collections import Counter

from .hl_checkpoint import verify
from .hl_config import batch_windows, digest
from .hl_data import Corpus
from .packing import TASKS, next_task
from .release import check_linked_coverage


def requests(cap, linked_positions):
    """Replay fixed task demand without consulting what the packer produced."""
    if type(linked_positions) is not int or linked_positions <= 0 or linked_positions % cap:
        raise ValueError("Misaligned linked position budget")
    demand = Counter()
    for _ in range(linked_positions // cap):
        task = next_task(demand, cap)
        demand[task] += cap
        yield task


def coverage(stream, cap, linked_positions):
    scheduled = requests(cap, linked_positions)
    demand = Counter()
    actual = Counter()
    shortfalls = Counter()
    for size, task in stream:
        if task == "plain":
            continue
        if size != cap:
            raise ValueError("Partial linked record")
        requested = next(scheduled, None)
        if requested is None:
            raise ValueError("Extra linked records outside the declared schedule")
        if task not in (requested, "span"):
            raise ValueError("Only cloze may substitute a requested task")
        demand[requested] += size
        actual[task] += size
        if task != requested:
            shortfalls[requested] += size
    if next(scheduled, None) is not None:
        raise ValueError("Missing scheduled linked records")
    if set(demand) != set(TASKS):
        raise ValueError("Insufficient linked examples for a complete curriculum")
    check_linked_coverage(cap, demand, shortfalls)
    return dict(requested=dict(demand), linked=dict(actual), shortfalls=dict(shortfalls))


def check_store(data, positions, linked_positions=None):
    if linked_positions is None:
        linked_positions = positions
    if type(linked_positions) is not int or not 0 < linked_positions <= positions:
        raise ValueError("Invalid linked position budget")
    n, rem = divmod(positions, data.width)
    if rem or n < 1 or n > data.windows("train") or data.report["fixture"]:
        raise ValueError("Insufficient or misaligned extension inventory")

    def rows():
        total = 0
        for window, size, task, mask in data.db.execute(
            """SELECT p.win,p.n,d.task,p.mask FROM pieces p JOIN docs d ON d.doc=p.doc
          WHERE p.split='train' AND win<? ORDER BY win,p.rowid""",
            (n,),
        ):
            if window != total // data.width or not 0 < size <= data.width - total % data.width:
                raise ValueError("Missing or overlapping extension window")
            if task != "plain" and size - 1 <= sum(b - a for a, b in json.loads(mask)):
                raise ValueError("Linked example has no active targets")
            total += size
            yield size, task
        if total != positions:
            raise ValueError("No padding in the declared extension budget")

    return coverage(rows(), data.width, linked_positions)


def extension(a, corpus, run):
    from .hl_evaluate import promotion

    if not a.parent or not a.extension:
        raise ValueError("Need a parent and a separate H/L extension plan")
    parent = verify(a.parent, training=True)
    prior = parent["run"]
    before = prior["config"]
    if "extension" in prior and parent["step"] != prior["extension"]["limit"]:
        raise ValueError("Complete the prior extension schedule before advancing")
    c = run["config"]
    cap = c["context"]
    prev = before["context"]
    if prior["phase"] != "train" or any(
        prior[k] != run[k]
        for k in (
            "tokenizer",
            "velocity",
            "variant",
            "history",
            "seed",
            "target",
            "world",
            "foundation",
            "horizon",
        )
    ):
        raise ValueError("Incompatible parent trajectory")
    if any(before[k] != c[k] for k in c if k not in ("capacity", "windows", "context")):
        raise ValueError("Incompatible extension shapes")
    plan = json.loads(a.extension.read_text())
    root = a.extension.parent
    nominal = plan["cap"]
    if nominal not in {
        4096: (16384,),
        16384: (65536,),
        65536: (131072, 262144, 524288),
        131072: (262144, 524288),
        262144: (524288,),
        524288: (1048576,),
    }.get(prev, ()):
        raise ValueError("Invalid context transition")
    ref = digest(parent) if prev == 4096 else prior["extension"]["reference"]
    chosen = nominal
    reason = "passed"
    if nominal > 65536:
        length = 524288 if nominal == 1048576 else 131072
        ev = json.loads((root / plan["gate"]).read_text())
        if (
            ev["suite"] != "gate"
            or ev["length"] != length
            or ev["fixture"]
            or ev["reference"] != ref
            or ev["checkpoint"] != digest(parent)
        ):
            raise ValueError("Stale context gate")
        passed = promotion(
            ev["retrieval"], ev["domains"], ev["baseline"], length, ev["capacity"], c["stride"]
        )
        if not passed:
            chosen = 131072 if nominal == 1048576 else 65536
            reason = f"failed {length} gate"
    if cap != chosen:
        raise ValueError(f"Required H/L context {chosen} after {reason}")
    positions = plan["positions"]
    linked_positions = plan.get("linked_positions", positions)
    if type(linked_positions) is not int or not 0 < linked_positions:
        raise ValueError("Invalid linked position budget")
    if type(positions) is not int or positions <= 0 or positions % (c["windows"] * cap):
        raise ValueError("Misaligned extension budget")
    limit = parent["step"] + positions // (cap * c["windows"])
    if limit > run["horizon"]:
        raise ValueError("Extension exceeds the pinned scheduler horizon")
    proofs = {}
    caps = {nominal}
    if nominal > 65536:
        caps.add(65536)
    if nominal == 1048576:
        caps.add(131072)
    for size in sorted(caps):
        if positions % (size * batch_windows(size)):
            raise ValueError("Misaligned fallback budget")
        store = corpus if size == chosen else Corpus(root / plan["stores"][str(size)])
        if store.width != size or store.manifest["tokenizer"] != corpus.manifest["tokenizer"]:
            raise ValueError("Incompatible fallback store")
        proofs[str(size)] = dict(
            data=store.digest, **check_store(store, positions, linked_positions)
        )
    return dict(
        origin=parent["step"],
        parent=digest(parent),
        reference=ref,
        decision=reason,
        limit=limit,
        linked_positions=linked_positions,
        proofs=proofs,
        plan=digest(plan),
    )
