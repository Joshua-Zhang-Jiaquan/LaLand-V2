"""One fresh cached or prepared request. Hooks for dense comparisons stay out of timing."""

from contextlib import ExitStack
from dataclasses import asdict, astuple
import gc
import math
import numpy as np
import torch

from incremental_time.run import body_work
from prepared_incremental import prepared, Native, Incremental, _Tap
from prepared_inference.audit import Casts
from prepared_inference.replica import _stamp
from read_time_131.run import meter
from reader_cost import stamp
from restart_audit import check, digest
from suffix_cache.oracle import _scan


def original(net, prefix, cached):
    return (Incremental if cached else Native)(net, prefix, "D")


def clocks(points):
    check(len(points) == 6, "missing clock")
    d = [[b - a for a, b in zip(line, line[1:])] for line in zip(*points, strict=True)]
    check(len(d) == 2 and min(min(v) for v in d) > 0, "invalid clock")
    return dict(cpu=d[0], wall=d[1])


def trial(net, k, x, y, *, inspect=False, repeat=True):
    check(k in ("A", "B", "C", "D") and not net.training
          and not torch.is_autocast_enabled("cpu") and not torch.is_inference_mode_enabled(),
          "fresh request required")
    replica, cached = k in "CD", k in "BD"
    init = _stamp(net)
    prefix = len(x)
    ids = np.asarray(x + y, dtype=np.int64) if inspect else None
    observed = []
    # Reconstruct the postings from exactly the visible tokens before acceptance.
    def observer(pos, e, posts):
        check(pos == prefix + len(observed)
              and posts == _scan(ids[:pos]), "posting divergence")
        observed.append((e, posts))

    gc.collect()
    setup_counts = None
    layout = None
    latency = [stamp()]
    with ExitStack() as context:
        enter = context.enter_context
        enter(torch.inference_mode())
        enter(torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=not replica))
        if replica:
            if inspect:
                with Casts(net) as setup:
                    reader = enter(prepared(net))
                setup_counts = dict(setup.stats)
                casts = enter(reader.casts())
            else:
                reader = enter(prepared(net))
            layout = asdict(reader.layout)
        else:
            calls = enter(meter(net))
            if inspect:
                casts = enter(Casts(net)).stats
                work = enter(body_work(net, True))
        latency.append(stamp())
        if replica:
            s = reader.session(x, "D", incremental=cached,
                               observer=observer if inspect else None)
            before = s.queries
        else:
            s = original(net, x, cached)
            before = dict(calls)
            if inspect:
                work.clear()
                s.reader = _Tap(s, observer)
        latency.append(stamp())
        it = s.teacher_forced(y)
        first = next(it)
        latency.append(stamp())
        rows = [first, *it]
        latency.append(stamp())
        if replica:
            after = s.queries
            positions = s.neural_position, s.lexical_position, s.count, s.pending
            if inspect:
                work = s.body_work
        else:
            after = dict(calls)
            positions = (s.reader.base.position, s.index.position, s.count,
                         s.reader.base.read is not None)
        scratch = dict(s.meter) if cached or replica else dict(
            neural_prefix=prefix, lexical_prefix=prefix, queries_per_block=2,
            layers=len(net.body), blocks=2, commits=2, accepted=64,
            body_positions_per_layer=2048, pointer_positions=2048, vocab_positions=64,
            block_kv_bytes=0, block_kv_peak_bytes=0)
        del it, s
    latency.append(stamp())
    check(init == _stamp(net), "mutation or hooks remained")
    check(positions == (prefix + 64, prefix + 64, 64, False)
          and [s.id for s in rows] == y and len(rows) == 64
          and [s.position for s in rows] == list(range(prefix, prefix + 64))
          and all(bool(s.lexical) == repeat for s in rows), "commit or posting error")
    check(after["reader"] == before["reader"] + 2
          and all(m["query"] == 2 * m["reader"] for m in (before, after)), "query count")
    witness = dict(signature=digest([astuple(s) for s in rows]),
                   active=sum(s.lexical for s in rows),
                   posterior_nll=math.fsum(s.nll.posterior for s in rows) / 64,
                   prefix=prefix, lexical=prefix, accepted=64,
                   prefill_queries=before["query"], decode_queries=after["query"] - before["query"])
    result = dict(path=k, observed=dict(observed=witness, work=scratch), **clocks(latency))
    if inspect:
        check(len(observed) == 64 and work == dict.fromkeys(range(len(net.body)), 64 if cached else 2048),
              "decoder work mismatch")
        audit = dict(setup=setup_counts, forward=dict(casts), body=work[0], layout=layout)
        return result, audit, [(e, step, posts) for step, (e, posts) in zip(rows, observed, strict=True)]
    return result
