"""Reproducible CPU profiling on random tokens. No data, checkpoints or accelerators."""

import argparse
import json
import os
import resource
import statistics
import time
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import torch

import architecture
from architecture import archive, memory, routing
from architecture.network import Model
from architecture.refinement import Refinement
import model as block


def setup(arm, n):
    settings = {
        "baseline": {},
        "hybrid": dict(
            memory="gated",
            retrieval="indexed",
            supervision="both",
            refinement="deterministic",
            rounds=2,
            location="persistent",
        ),
        "ar": dict(
            memory="gated",
            retrieval="indexed",
            supervision="evidence",
            refinement="deterministic",
            rounds=2,
            location="local",
            hierarchy=False,
            decoder="ar",
        ),
        "latent": dict(
            memory="gated",
            retrieval="indexed",
            supervision="both",
            refinement="diffusion",
            rounds=2,
            location="persistent",
        ),
    }
    c = architecture.preset("tiny", max_seq=n + 32, **settings[arm])
    model = architecture.build_model(c)
    ids = torch.randint(c.text_vocab, (1, n))
    ans = torch.zeros_like(ids, dtype=torch.bool)
    labels = torch.full((1, n // 32, 2), -1, dtype=torch.long)
    labels[:, 17::19] = torch.tensor([1, 7])
    teacher = torch.randn(1, n, c.d_model) if arm == "latent" else None
    rows = (ids, *architecture.corruption(ids, ans, 944, decoder=c.decoder))
    return model, rows, labels, teacher


def track(stack, totals):
    # Nested calls overlap. Use the totals to locate work, never add them.
    def timer(fn, key):
        def call(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            totals[key] += time.perf_counter() - start
            return result

        return call

    for obj, names in [
        (block, ("read_partition", "state_of", "phi")),
        (memory, ("partition", "scan")),
        (archive, ("lookup", "shortlist")),
        (archive.Pages, ("fetch",)),
        (routing, ("gain_labels", "evidence_loss", "select")),
        (Refinement, ("forward",)),
        (Model, ("_ce", "_pages", "denoise", "prepare")),
    ]:
        for name in names:
            stack.enter_context(patch.object(obj, name, timer(getattr(obj, name), name)))


def training(model, rows, labels, teacher, policy, detail):
    model.zero_grad(set_to_none=True)
    totals = Counter()
    with ExitStack() as stack:
        if detail:
            track(stack, totals)
        cpu_start = time.process_time()
        start = time.perf_counter()
        out = model(*rows, evidence=labels, teacher=teacher, seeds=[1142], policy=policy)
        loss = out[0].mean() / rows[0].numel() + 0.05 * out[1].mean() + 0.01 * out[3].mean()
        mid = time.perf_counter()
        loss.backward()
        end = time.perf_counter()
        cpu_end = time.process_time()
    if not loss.isfinite() or not all(
        p.grad is not None and p.grad.isfinite().all()
        for p in model.parameters()
        if p.requires_grad
    ):
        raise ArithmeticError("nonfinite loss or missing gradient")
    return dict(
        loss=float(loss.detach()),
        forward_ms=(mid - start) * 1000,
        backward_ms=(end - mid) * 1000,
        total_ms=(end - start) * 1000,
        process_ms=(cpu_end - cpu_start) * 1000,
        timers_ms={k: round(1000 * v, 2) for k, v in totals.most_common()},
    )


def stats(runs, key):
    values = [x[key] for x in runs]
    return [round(y, 2) for y in (min(values), statistics.median(values), max(values))]


@torch.no_grad()
def prefill(model, ids, lengths, depths):
    model.eval()
    results = []
    for n in lengths:
        for depth in depths if model.cfg.refinement != "none" else [1]:
            before = time.perf_counter()
            state = model.commit(ids[:, :n], diagnostics={"rounds": depth})
            middle = time.perf_counter()
            logits = model.predict(state, generate=False, diagnostics={"rounds": depth})[0]
            after = time.perf_counter()
            if not logits.isfinite().all():
                raise ArithmeticError("invalid inference")
            results.append(
                dict(
                    positions=n,
                    rounds=depth,
                    prefill_ms=round((middle - before) * 1000, 2),
                    prediction_ms=round((after - middle) * 1000, 2),
                    chunks=len(state.keys.chunks),
                )
            )
    return results


@torch.no_grad()
def pair_gain(model, rows, repeats):
    ids, mask, t, _ = rows
    x = ids.reshape(1, -1, 32)
    rot = model.rotation(x)
    plan, bank, _, aux, _ = model.prepare(x, rot)
    h, anchor, _ = model.denoise(x.masked_fill(mask, model.cfg.mask_id), t, rot, plan, bank)
    expanded = aux._replace(features=None)
    runs = {"cached": [], "expanded": []}
    expected = None
    for i in range(repeats + 1):
        pair = [("cached", aux), ("expanded", expanded)]
        for key, ctx in pair[:: (-1 if i % 2 else 1)]:
            start = time.process_time_ns()
            observed = routing.gain_labels(anchor, ctx, False)
            elapsed = (time.process_time_ns() - start) / 1e6
            if expected is None:
                expected = observed
            if not torch.equal(expected, observed):
                raise ArithmeticError("cached and expanded gain labels differ")
            if i:
                runs[key].append(round(elapsed, 2))
    return {key: round(statistics.median(values), 2) for key, values in runs.items()}


def pair_steps(model, rows, labels, teacher, policy, repeats):
    original = routing.gain_labels

    def expanded(anchor, ctx, causal):
        return original(anchor, ctx._replace(features=None), causal)

    runs = {"cached": [], "expanded": []}
    reference = None
    for i in range(repeats + 1):
        for key, fn in [("cached", original), ("expanded", expanded)][:: (-1 if i % 2 else 1)]:
            with patch.object(routing, "gain_labels", fn):
                observed = training(model, rows, labels, teacher, policy, False)
            if reference is None:
                reference = observed["loss"]
            if reference != observed["loss"]:
                raise ArithmeticError("cached and expanded objectives differ")
            if i:
                runs[key].append(observed["process_ms"])
    return {key: round(statistics.median(values), 2) for key, values in runs.items()}


def main():
    if any(os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1")
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["baseline", "hybrid", "ar", "latent"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--prefill", action="store_true")
    p.add_argument("--pair-gain", action="store_true")
    p.add_argument("--pair-steps", action="store_true")
    p.add_argument("--policy", nargs=3, type=int, default=[2, 1536, 64])
    opts = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(621)
    print(
        json.dumps(
            dict(
                platform="cpu",
                threads=torch.get_num_threads(),
                torch=torch.__version__,
                repeats=opts.repeats,
                policy=opts.policy,
                positions=16384,
                batch=1,
            )
        ),
        flush=True,
    )
    for arm in opts.arms:
        torch.manual_seed(621)
        model, rows, labels, teacher = setup(arm, 16384)
        if opts.pair_steps:
            if model.cfg.supervision in ("gain", "both"):
                summary = pair_steps(model, rows, labels, teacher, opts.policy, opts.repeats)
                print(json.dumps(dict(arm=arm, median_step_process_ms=summary)), flush=True)
            continue
        if opts.pair_gain:
            if model.cfg.supervision in ("gain", "both"):
                print(
                    json.dumps(
                        dict(arm=arm, median_process_ms=pair_gain(model, rows, opts.repeats))
                    ),
                    flush=True,
                )
            continue
        training(model, rows, labels, teacher, opts.policy, False)
        runs = [
            training(model, rows, labels, teacher, opts.policy, True) for _ in range(opts.repeats)
        ]
        summary = {key: stats(runs, key) for key in ("forward_ms", "backward_ms", "total_ms")}
        result = dict(
            arm=arm,
            loss=runs[-1]["loss"],
            min_median_max=summary,
            peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            nested_timers_last_ms=runs[-1]["timers_ms"],
        )
        if opts.prefill:
            model, rows, _, _ = setup(arm, 65536)
            result["inference"] = prefill(
                model, rows[0], (4096, 8192, 16384, 32768, 65536), (1, 2, 4, 8)
            )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
