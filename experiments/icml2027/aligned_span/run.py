"""Single-thread CPU comparison with generated requests and a frozen F2 boundary."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, astuple
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from weakref import ref

import numpy as np
import torch
from torch.utils._pytree import tree_flatten

from aligned_time.session import prepared
from distant_sums.reader import load
from fixed_attention import Session as Fixed
from incremental_time.audit import clean, distribution
from prepared_incremental import _Tap
from prepared_inference.audit import Casts
from prepared_inference.replica import _stamp
from prepared_time.run import trace, emit
import read_time_131 as old
from read_time_131 import Session as Native
from read_time_131.run import meter
from reader_cost import ORDERS, stamp
from suffix_cache.oracle import _scan
from . import (
    HEADER,
    INPUTS,
    CHECKPOINT,
    CONFIG,
    OPS,
    PARENT,
    HERE,
    check,
    digest,
    read,
    baseline,
    files,
    verify,
    validate_audit,
)
from .stats import summarize, intervals


def _fresh(net):
    check(
        not net.training
        and not torch.is_autocast_enabled("cpu")
        and not torch.is_inference_mode_enabled()
        and torch.get_num_threads() == 1,
        "fresh single-thread request required",
    )
    initial = _stamp(net)
    gc.collect()
    return initial


def _observed(rows, y, width, prefix, n, before, after, repeat):
    check(
        len(rows) == len(y) == 64
        and [t.id for t in rows] == y
        and [t.position for t in rows] == list(range(prefix, prefix + 64))
        and all(bool(t.lexical) == repeat for t in rows)
        and before == dict(reader=0, query=0)
        and after == dict(reader=2, query=2 * n),
        "decision, posting or refiner count",
    )
    return dict(
        signature=digest([astuple(t) for t in rows]),
        posterior_nll=math.fsum(t.nll.posterior for t in rows) / 64,
        active=sum(t.lexical for t in rows),
        accepted=len(rows),
        lexical=prefix,
        prefix=width,
        prefill_queries=before["query"],
        decode_queries=after["query"] - before["query"],
    )


def timed(net, key, x, y, origin):
    """Only the aligned prepared request, including synchronous release."""
    width, n = CONFIG[key]
    initial = _fresh(net)
    points = [stamp()]
    with torch.inference_mode(), torch.autocast(
        "cpu", dtype=torch.bfloat16, cache_enabled=False
    ), prepared(net) as owner:
        handle = ref(owner._replica)
        layout = asdict(owner.layout)
        points.append(stamp())
        s = owner.session(x, key, incremental=True)
        before = s.queries
        points.append(stamp())
        it = s.teacher_forced(y)
        first = next(it)
        points.append(stamp())
        rows = [first, *it]
        points.append(stamp())
        state = s.neural_position, s.lexical_position, s.count, s.pending
        after, work = s.queries, s.meter
        del it, s
    points.append(stamp())
    check(handle() is None and _stamp(net) == initial, "replica release or source mutation")
    check(state == (width + 64, len(x) + 64, 64, False), "wrong end position")
    observed = _observed(rows, y, width, len(x), n, before, after, True)
    points = [[a - b for a, b in zip(p, origin, strict=True)] for p in points]
    return dict(
        path=key,
        stamps=points,
        **intervals(points),
        result=dict(observed=observed, work=work, layout=layout),
    )


@contextmanager
def _projections(model, width):
    """Actual QKV, output and FFN input sizes on every call in every layer."""
    calls = Counter()

    def measure(i, name):
        def record(layer, args, output):
            check(args[0].size(-2) == width and output.size(-2) == width, "wrong projection width")
            calls[i, name] += 1

        return record

    with ExitStack() as scope:
        for i, layer in enumerate(model.body):
            for name in OPS:
                scope.callback(getattr(layer, name).register_forward_hook(measure(i, name)).remove)
        yield
        check(
            calls == {(i, name): 64 for i in range(len(model.body)) for name in OPS},
            "skipped or duplicate projection",
        )


def _scratch(s, net):
    kv = s._inner.reader.base.net._scratch
    cfg = net.cfg
    items = [z for pair in kv for z in pair]
    stores = [z.untyped_storage() for z in items]
    size = sum(st.nbytes() for st in stores)
    check(
        len(kv) == len(net.body)
        and all(len(pair) == 2 for pair in kv)
        and len({v.data_ptr() for v in stores}) == len(items)
        and all(
            z.shape == (1, 1, cfg.kv_heads, 79, cfg.dh)
            and z.dtype == torch.bfloat16
            and z.device.type == "cpu"
            and z.is_contiguous()
            and st.nbytes() == z.numel() * 2
            for z, st in zip(items, stores, strict=True)
        )
        and size == s.meter["block_kv_bytes"],
        "incorrect KV allocation",
    )
    return size


def _commit(carry, tokens):
    """Stream a bit fingerprint over every chronological carry tensor."""
    check(
        carry.keys.size(1) * 16 == carry.values.size(1) * 16 == len(tokens)
        and torch.equal(carry.copy_ids.dense().flatten(), torch.tensor(tokens, dtype=torch.int32)),
        "incomplete clean history",
    )
    leaves, spec = tree_flatten(carry)
    h = sha256(str(spec).encode())
    for x in leaves:
        if torch.is_tensor(x):
            h.update(repr((tuple(x.shape), str(x.dtype))).encode())
            h.update(memoryview(x.detach().contiguous().reshape(-1).view(torch.uint8).numpy()))
        else:
            check(x is None or type(x) in (bool, int), "unsupported carry leaf")
            h.update(repr(x).encode())
    return h.hexdigest()


def inspect(net, key, x, y, *, candidate, repeat):
    """Untimed comparison, using fresh states and one emission per decision."""
    width, n = CONFIG[key]
    prefix = len(x)
    content = np.asarray(x + y, dtype=np.int64)
    raw, rows, commits, scratch, cursors = [], [], [], [], []

    def observe(pos, e, posts):
        check(pos == prefix + len(raw) and posts == _scan(content[:pos]), "noncausal postings")
        check(
            e.logits.shape == (net.cfg.text_vocab,)
            and e.logits.dtype == np.float32
            and len(e.pointer) == len(e.valid) == len(e.ids) == 32,
            "missing vocabulary or pointer",
        )
        raw.append((e, posts))

    initial = _fresh(net)
    setup = layout = None
    with ExitStack() as ctx:
        enter = ctx.enter_context
        enter(torch.inference_mode())
        enter(torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False))
        if candidate:
            with Casts(net) as creation:
                owner = enter(prepared(net))
            setup = dict(creation.stats)
            layout = asdict(owner.layout)
            casts = enter(owner.casts())
            s = owner.session(x, key, incremental=True, observer=observe)
            check(type(s._inner) is Fixed, "expected both attention axes restored")
            before = s.queries
            active = owner._replica
        else:
            totals = enter(meter(net))
            casts = enter(Casts(net)).stats
            s = Native(net, x, key)
            before = dict(totals)
            s.reader = _Tap(s, observe)
            active = net
        projection_width = 1 if candidate else 32
        enter(_projections(active, projection_width))
        for i, step in enumerate(s.teacher_forced(y)):
            check(len(raw) == i + 1 and step.id == y[i], "wrong pre-update trace")
            e, posts = raw[i]
            distribution(e, step, posts)
            rows.append(step)
            if candidate:
                neural, absolute, pending = s.neural_position, s.lexical_position, s.pending
            else:
                neural, absolute, pending = (
                    s.reader.base.position,
                    s.index.position,
                    s.reader.base.read is not None,
                )
            check(
                (neural, absolute, s.count, pending)
                == (width + i + 1, prefix + i + 1, i + 1, i % 32 != 31),
                "cursor or partial block mismatch",
            )
            cursors.append([step.position, neural - 1, absolute, neural])
            if i % 32 == 0:
                scratch.append(_scratch(s, net) if candidate else 0)
            if i % 32 == 31:
                commits.append(
                    _commit(s.carry() if candidate else s.reader.base.state, x[-width:] + y[: i + 1])
                )
        if candidate:
            check(s.body_work == dict.fromkeys(range(len(net.body)), 64), "inconsistent QKV hooks")
            after, work = s.queries, s.meter
        else:
            after = dict(totals)
            work = dict(
                neural_prefix=width,
                lexical_prefix=prefix,
                queries_per_block=n,
                layers=len(net.body),
                blocks=2,
                commits=len(commits),
                accepted=s.count,
                body_positions_per_layer=2048,
                pointer_positions=2048,
                vocab_positions=64,
                block_kv_bytes=0,
                block_kv_peak_bytes=0,
            )
        del active, s
    check(initial == _stamp(net), "model changed during audit")
    observed = _observed(rows, y, width, prefix, n, before, after, repeat)
    fingerprint = trace([(e, t, posts) for t, (e, posts) in zip(rows, raw, strict=True)])
    return dict(
        result=dict(observed=observed, work=work, layout=layout),
        trace=fingerprint,
        timeline=digest(cursors),
        commits=commits,
        setup=setup,
        forward=dict(casts),
        projections=dict.fromkeys(OPS, 64 * projection_width),
        scratch=scratch,
    )


def compare(net, key, x, y, repeat):
    group = {
        label: inspect(net, key, x, y, candidate=label == "prepared", repeat=repeat)
        for label in ("native", "prepared")
    }
    a, b = group["native"], group["prepared"]
    check(
        a["result"]["observed"] == b["result"]["observed"]
        and all(a[k] == b[k] for k in ("trace", "timeline", "commits")),
        f"numerical gate failed for path {key}",
    )
    return group


def run(root):
    check(
        torch.get_num_threads() == 1 and old.CONFIG == CONFIG and old.CHECKPOINT == CHECKPOINT,
        "unexpected geometry or thread count",
    )
    reference, dense, layout = baseline()
    old.verify_record(read(HERE.parent / "read_time_131/trained-11394.json", PARENT))
    x, y = old.fixture()
    other = clean()
    check(dict(repeat=old.verify_fixture(x, y), clean=digest(other)) == INPUTS, "fixture changed")
    sources = files()
    net, info = load(root / "results/iterative-v4-f2-s42/step-011394.pt", CHECKPOINT, old.WIDTH)
    check(
        (info["cycle"], info["arm"], info["seed"], info["step"], info["positions"])
        == (4, "F2", 42, 11394, 7852516352),
        "incorrect checkpoint",
    )
    audit = {}
    for label, (u, v) in (("repeat", (x, y)), ("clean", other)):
        audit[label] = {}
        for key in CONFIG:
            audit[label][key] = compare(net, key, u, v, label == "repeat")
            emit("verified", label, key)
    expected = validate_audit(audit, reference, dense, layout)
    origin = stamp()
    rows = []
    for j, order in enumerate(("ABCD", *ORDERS)):
        rows.append([])
        for key in order:
            entry = timed(net, key, x, y, origin)
            check(entry["result"] == expected[key], "timing replay changed predictions or work")
            rows[-1].append(entry)
            emit("timed", j, key)
    runtime = dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        torch=str(torch.__version__),
        cpu_capability=torch.backends.cpu.get_cpu_capability(),
    )
    data = dict(
        **HEADER,
        runtime=runtime,
        files=sources,
        audit=audit,
        trials=rows,
        report=summarize(rows, expected),
    )
    verify(data)
    return data


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(run(p.parse_args().root), sort_keys=True, allow_nan=False, indent=2))
