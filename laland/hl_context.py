"""Extension-specific replay. The 4K H/L pilot never inherits V2's A–E proofs."""

import json
from collections import Counter

from .hl_checkpoint import verify
from .hl_config import digest
from .hl_data import Corpus
from .packing import TASKS, next_task
from .release import check_linked_coverage


def coverage(stream, cap):
    demand = Counter()
    actual = Counter()
    for size, task in stream:
        if task == "plain":
            continue
        if size != cap:
            raise ValueError("Partial linked record")
        requested = next_task(demand, size)
        if task not in (requested, "span"):
            raise ValueError("Only cloze may substitute a requested task")
        demand[requested] += size
        actual[task] += size
    if set(demand) != set(TASKS):
        raise ValueError("Insufficient linked examples for a complete curriculum")
    check_linked_coverage(cap, demand, demand - actual)
    return dict(requested=dict(demand), linked=dict(actual), shortfalls=dict(demand - actual))


def check_store(data, positions):
    n, rem = divmod(positions, data.width)
    if rem or n < 1 or n > data.windows("train") or data.report["fixture"]:
        raise ValueError("Insufficient or misaligned extension inventory")

    def rows():
        total = 0
        for size, task in data.db.execute(
            """SELECT p.n,d.task FROM pieces p JOIN docs d ON d.doc=p.doc
          WHERE p.split='train' AND win<? ORDER BY win,p.rowid""",
            (n,),
        ):
            total += size
            yield size, task
        if total != positions:
            raise ValueError("No padding in the declared extension budget")

    return coverage(rows(), data.width)


def extension(a, corpus, run):
    from .hl_evaluate import promotion

    if not a.parent or not a.extension:
        raise ValueError("Need a parent and a separate H/L extension plan")
    parent = verify(a.parent, training=True)
    prior = parent["run"]
    before = prior["config"]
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
        passed = promotion(ev["retrieval"], ev["domains"], ev["baseline"], length, ev["capacity"])
        if not passed:
            chosen = 131072 if nominal == 1048576 else 65536
            reason = f"failed {length} gate"
    if cap != chosen:
        raise ValueError(f"Required H/L context {chosen} after {reason}")
    positions = plan["positions"]
    if type(positions) is not int or positions % (c["windows"] * cap):
        raise ValueError("Misaligned extension budget")
    proofs = {}
    caps = {nominal}
    if nominal > 65536:
        caps.add(65536)
    if nominal == 1048576:
        caps.add(131072)
    for size in sorted(caps):
        store = corpus if size == chosen else Corpus(root / plan["stores"][str(size)])
        if store.width != size or store.manifest["tokenizer"] != corpus.manifest["tokenizer"]:
            raise ValueError("Incompatible fallback store")
        proofs[str(size)] = dict(data=store.digest, **check_store(store, positions))
    return dict(
        origin=parent["step"],
        parent=digest(parent),
        reference=ref,
        decision=reason,
        limit=parent["step"] + positions // (cap * c["windows"]),
        proofs=proofs,
        plan=digest(plan),
    )
