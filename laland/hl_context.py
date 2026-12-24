"""Extension-specific replay. The 4K H/L pilot never inherits V2's A–E proofs."""

import json
import sqlite3
from collections import Counter
from contextlib import closing

from .data import checksum
from .hl_checkpoint import verify
from .hl_config import PROFILE_STEPS, batch_windows, digest
from .hl_data import Corpus, require_scheduled_sources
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


def ancestors(parent, plan, root):
    """Bind the ordered store history to the parent, including repeated fallback caps."""
    prior = parent["run"]
    chain = [dict(x) for x in prior.get("extension", {}).get("ancestors", [])]
    paths = plan.get("ancestors")
    if (
        not isinstance(paths, list)
        or len(paths) != len(chain) + 1
        or any(not isinstance(path, str) or not path for path in paths)
    ):
        raise ValueError("Supply all ancestor store directories in chronological order")
    chain.append(
        dict(
            data=prior["data"],
            width=prior["config"]["context"],
            windows=(parent["step"] - prior["origin"]) * prior["config"]["windows"],
        )
    )
    ledgers = []
    for name, record in zip(paths, chain, strict=True):
        manifest = root / name / "manifest.json"
        ledger = root / name / "ledger.sqlite"
        if checksum(manifest) != record["data"]:
            raise ValueError("Wrong ancestor store or order")
        info = json.loads(manifest.read_text())
        if (
            info["width"] != record["width"]
            or info["complete"] is not True
            or info["fixture"] is not False
            or checksum(ledger) != info["ledger"]
            or not 0 < record["windows"] <= info["splits"]["train"]["windows"]
        ):
            raise ValueError("Invalid ancestor ledger or consumed window count")
        # The 4K prefix can contain padding. Count the actual consumed positions
        # from the authenticated batch ledger, including every earlier stage.
        count, tail = divmod(record["windows"], batch_windows(record["width"]))
        uri = ledger.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            batches, positions = db.execute(
                "SELECT count(DISTINCT batch),sum(positions) FROM exposure WHERE batch>=0 AND batch<?",
                (count,),
            ).fetchone()
        if (
            tail
            or batches != count
            or type(positions) is not int
            or not 0 < positions <= record["windows"] * record["width"]
            or record.get("positions", positions) != positions
        ):
            raise ValueError("Invalid ancestor position count")
        record["positions"] = positions
        ledgers.append((ledger, record["windows"]))
    return chain, ledgers


def disjoint(store, positions, ledgers):
    """Compare indexed keys on disk. Unused training tails may be scheduled later."""
    db = store.db
    for ledger, consumed in ledgers:
        db.execute(
            "ATTACH DATABASE ? AS previous", (ledger.resolve().as_uri() + "?mode=ro&immutable=1",)
        )
        try:
            for field in ("doc", "grp", "content"):
                overlap = db.execute(
                    f"""
                    SELECT 1 FROM main.docs n JOIN previous.docs o ON n.{field}=o.{field}
                    WHERE (n.split!='train' AND o.split!='train' AND n.split!=o.split)
                    OR (n.split='train' AND EXISTS (
                          SELECT 1 FROM main.pieces p WHERE p.doc=n.doc
                          AND p.split='train' AND p.win<:scheduled)
                        AND (o.split!='train' OR o.reason IN ('prior_holdout','benchmark')
                          OR EXISTS (SELECT 1 FROM previous.pieces p WHERE p.doc=o.doc
                                     AND p.split='train' AND p.win<:consumed)))
                    OR ((n.split!='train' OR n.reason IN ('prior_holdout','benchmark'))
                        AND EXISTS (SELECT 1 FROM previous.pieces p WHERE p.doc=o.doc
                                    AND p.split='train' AND p.win<:consumed))
                    LIMIT 1""",
                    dict(scheduled=positions // store.width, consumed=consumed),
                ).fetchone()
                if overlap:
                    raise ValueError("Cross-stage split conflict or repeated training " + field)
        finally:
            db.execute("DETACH DATABASE previous")


def stage_limits(nominal, positions, start, horizon):
    """All applicable replays must fit both release evidence and the pinned schedule."""
    caps = {nominal}
    if nominal > 65536:
        caps.add(65536)
    if nominal == 1048576:
        caps.add(131072)
    limits = {}
    for size in sorted(caps):
        steps, remainder = divmod(positions, size * batch_windows(size))
        if remainder:
            raise ValueError(f"Misaligned extension or fallback budget at {size}")
        if steps < PROFILE_STEPS:
            raise ValueError(f"Context {size} needs at least {PROFILE_STEPS} updates for profiling")
        if start + steps > horizon:
            raise ValueError(f"Context {size} exceeds the pinned scheduler horizon")
        limits[size] = start + steps
    return limits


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
            or ev["fixture"] is not False
            or ev["reference"] != ref
            or ev["checkpoint"] != digest(parent)
        ):
            raise ValueError("Stale context gate")
        passed = promotion(
            ev["retrieval"],
            ev["domains"],
            ev["baseline"],
            length,
            ev["capacity"],
            c["stride"],
            c["topk"],
            c["text_vocab"],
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
    limits = stage_limits(nominal, positions, parent["step"], run["horizon"])
    chain, ledgers = ancestors(parent, plan, root)
    proofs = {}
    for size in limits:
        store = corpus if size == chosen else Corpus(root / plan["stores"][str(size)])
        if store.width != size or store.manifest["tokenizer"] != corpus.manifest["tokenizer"]:
            raise ValueError("Incompatible fallback store")
        coverage_proof = check_store(store, positions, linked_positions)
        exposure = store.exposure(0, positions // (size * batch_windows(size)))
        require_scheduled_sources(exposure)
        proofs[str(size)] = dict(data=store.digest, exposure=exposure, **coverage_proof)
        disjoint(store, positions, ledgers)
    return dict(
        ancestors=chain,
        origin=parent["step"],
        parent=digest(parent),
        reference=ref,
        decision=reason,
        limit=limits[chosen],
        linked_positions=linked_positions,
        proofs=proofs,
        plan=digest(plan),
    )
