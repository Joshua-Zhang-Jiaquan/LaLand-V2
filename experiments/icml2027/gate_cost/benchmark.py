"""Opt-in single-thread CPU timings of three frozen lexical selectors on generated IDs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import torch

from architecture import archive, lexical
from contiguous_gate import lookup as contiguous
from cued_gate import lookup as cued

from . import plan
from .plan import MODES, WORKLOADS, check


ROUTES = dict(lexical=lexical.lookup, contiguous=contiguous.lookup, cued=cued.lookup)


def _digest(*tensors):
    """Length- and dtype-delimited little-endian tensor digests, outside timing."""
    h = hashlib.sha256()
    for tensor in tensors:
        a = tensor.contiguous().numpy()
        h.update(f"{a.dtype.name}:{a.shape}:".encode())
        if sys.byteorder != "little":
            a = a.byteswap()
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _snapshots(x):
    """Build eight distinct immutable pre-read states and a terminal index.

    Commit the prompt in up to 4096-token segments, followed by eight
    32-token writes. The final index checks the independent one-shot write.
    None of this setup enters the selector timers.
    """
    n = x.size(1)
    pos = torch.arange(0, n, 2, device="cpu")
    full = (x, pos, 0, None, archive.Pages((x,)), 1)
    prior = ids = None
    reads = []
    offset = 0
    for stop in (*range(256, n - 16, 256), n - 16, *range(n - 14, n + 1, 2)):
        if offset >= n - 16:
            reads.append((None, pos[offset // 2 : offset // 2 + 1], offset, prior, ids, 1))
        new = x[:, offset:stop]
        ids = archive.Pages.append(ids, new)
        _, prior = lexical.lookup(
            new, pos[offset // 2 : stop // 2], offset, prior, ids, 1, skip=True
        )
        offset = stop
    check(
        [len(args[4].chunks) for args in reads] == plan.archive_counts(n * 16),
        "archive segmentation changed",
    )
    return dict(train_chunk=(full,), read_256=tuple(reads)), prior


def _state_hash(calls, terminal):
    return _digest(
        terminal,
        *(a[3] for a in calls["read_256"]),
        *(x for a in calls["read_256"] for x in a[4].chunks),
    )


def _verify(outputs, rank, calls, terminal):
    for i, ((order, index), args) in enumerate(zip(outputs, calls, strict=True)):
        if args[0] is None:
            check(index is args[3], "read changed the index")
            expected = rank[:, i : i + 1]
        else:
            check(torch.equal(index, terminal), "streaming and full writes disagree")
            expected = rank
        check(torch.equal(order, expected), "unstable ranking")


def _reference(calls, terminal, expected, costs):
    """Validate full 62-slot rankings, synthetic paired cases and exact meters."""
    ranks = {}
    for workload, steps in calls.items():
        ranks[workload] = {}
        for mode, fn in ROUTES.items():
            outputs = []
            totals = Counter()
            for args in steps:
                diagnostics = {}
                outputs.append(fn(*args, diagnostics=diagnostics))
                work = diagnostics["lexical"]
                totals.update(
                    {k: v for k, v in work.items() if k not in ("index_bytes", "raw_id_bytes")}
                )
            wanted = costs[workload][mode]["meter"]
            check(totals == Counter(wanted), "static and executed work differ")
            order = torch.cat([r for r, _ in outputs], dim=1)
            _verify(outputs, order, steps, terminal)
            ranks[workload][mode] = order
            if workload == "train_chunk":
                pos = steps[0][1]
                check(
                    order.shape == (1, len(pos), 62) and order.dtype == torch.long,
                    "invalid lexical rank shape",
                )
                check(
                    bool(((order == -1) | ((order >= 0) & (order < pos[:, None] - 1))).all()),
                    "noncausal address",
                )
                ordered = order.sort(-1).values
                check(
                    not ((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] >= 0)).any(),
                    "duplicate address",
                )
            else:
                check(torch.equal(order, ranks["train_chunk"][mode][:, -8:]), "read replay changed")
                check(
                    order[0, :, :2].tolist() == [list(pair) for pair in expected[mode]],
                    "synthetic controls changed",
                )
            del outputs
    return ranks


def _invoke(fn, steps):
    return tuple(fn(*args) for args in steps)


def _rounds(steps, terminal, ranks, document, workload, repeats):
    """One untimed warm-up per mode, then balanced paired trials."""
    for mode in MODES:
        _verify(_invoke(ROUTES[mode], steps), ranks[mode], steps, terminal)
    trials = []
    for order in plan.orders(document, workload, repeats):
        sample = {}
        for mode in order:
            fn = ROUTES[mode]
            start = time.perf_counter_ns()
            cpu = time.process_time_ns()
            outputs = _invoke(fn, steps)
            process = time.process_time_ns() - cpu
            elapsed = time.perf_counter_ns() - start
            sample[mode] = dict(wall_ns=elapsed, process_ns=process)
            _verify(outputs, ranks[mode], steps, terminal)
            del outputs
        trials.append(dict(order=order, times=sample))
    return trials


def _document(length, document, repeats, costs):
    values, expected = plan.generated(length, document)
    x = torch.tensor(values, dtype=torch.int32, device="cpu").reshape(1, -1, 16)
    del values
    input_hash = _digest(x)
    t0 = time.perf_counter_ns()
    calls, terminal = _snapshots(x)
    setup = time.perf_counter_ns() - t0
    state_hash = _state_hash(calls, terminal)
    ranks = _reference(calls, terminal, expected, costs)
    order = WORKLOADS if document % 2 == 0 else WORKLOADS[::-1]
    samples = {w: _rounds(calls[w], terminal, ranks[w], document, w, repeats) for w in order}
    check(
        _digest(x) == input_hash and _state_hash(calls, terminal) == state_hash,
        "fixture or cached state mutated",
    )
    changes = {}
    for w, row in ranks.items():
        changes[w] = {
            new + "_vs_" + old: int((row[new][..., :2] != row[old][..., :2]).any(-1).sum())
            for i, new in enumerate(MODES)
            for old in MODES[:i]
        }
    proof = dict(
        input_sha256=input_hash,
        state_sha256=state_hash,
        different_pairs=changes,
        rank_sha256={w: {m: _digest(v) for m, v in row.items()} for w, row in ranks.items()},
    )
    return dict(proof=proof, workload_order=order, setup_wall_ns=setup, trials=samples)


@torch.inference_mode()
def run(length=16384, documents=8, repeats=6):
    """Generate batch-one documents and time only CPU selector calls."""
    plan.validate(length, documents, repeats)
    check(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "require one CPU intra-op and inter-op thread",
    )
    costs = {w: {m: plan.static_cost(length, w, m) for m in MODES} for w in WORKLOADS}
    rows = [_document(length, d, repeats, costs) for d in range(documents)]
    proofs = [doc["proof"] for doc in rows]
    check(len({p["input_sha256"] for p in proofs}) == documents, "duplicate synthetic document")
    digest = hashlib.sha256(
        json.dumps(proofs, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    estimates = {
        w: plan.summarize([[r["times"] for r in doc["trials"][w]] for doc in rows])
        for w in WORKLOADS
    }
    files = dict(
        benchmark=Path(__file__),
        plan=Path(plan.__file__),
        archive=Path(archive.__file__),
        lexical=Path(lexical.__file__),
        contiguous=Path(contiguous.__file__),
        cued=Path(cued.__file__),
    )
    return dict(
        scope="synthetic_cpu_selector_only",
        length=length,
        documents=documents,
        batch=1,
        seed=plan.SEED,
        repeats=repeats,
        warmups_per_mode=1,
        bootstrap_document_draws=plan.DRAWS,
        threads=1,
        torch=str(torch.__version__),
        python=platform.python_version(),
        machine=platform.machine(),
        source_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
        correctness_sha256=digest,
        costs=costs,
        estimates=estimates,
        observations=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--length", type=int, choices=plan.LENGTHS, default=16384)
    parser.add_argument("--documents", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    plan.validate(args.length, args.documents, args.repeats)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(run(**vars(args)), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
