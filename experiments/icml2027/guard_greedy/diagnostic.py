"""Generated-input CPU diagnostic. Dense storage is confined to this oracle."""

import math

import numpy as np

from dual_greedy import check

from . import Session


def _scan(history, size):
    """Independently rescan literal IDs, including overlapping continuations."""
    hits = []
    for p in range(len(history) - 1, 3, -1):
        if history[p - 4 : p] == history[-4:]:
            length = max(n for n in range(4, min(16, p) + 1) if history[p - n : p] == history[-n:])
            hits.append((length, history[p]))
            if len(hits) == 4:
                break
    best = max((n for n, _ in hits), default=0)
    votes = np.zeros(size)
    for n, token in hits:
        if n == best:
            votes[token] += 1
    if best:
        votes /= votes.sum()
    return best, votes


def _base(emission):
    x = emission.logits.astype(np.float64)
    v = np.exp(x - x.max())
    v /= v.sum()
    p = np.zeros_like(v)
    for k, ok, logit in zip(emission.ids, emission.valid, emission.pointer, strict=True):
        if ok:
            p[k] += math.exp(logit)
    if p.any():
        p /= p.sum()
    a, b = math.exp(emission.log_keep), math.exp(emission.log_copy)
    return (a * v + b * p) / (a + b)


class Dense:
    """Maintain four independent sequence likelihoods on the same visible history."""

    def __init__(self, prefix, start):
        self.seen = list(prefix)
        self.start = start
        beta = 2 ** (-0.25)
        self.log_weight = np.log([1.0, beta, (1 - beta) / 2, (1 - beta) / 2])

    def predict(self, e):
        p = _base(e)
        b, near = _scan(self.seen[self.start :], len(p))
        f, far = _scan(self.seen, len(p))
        strict = far if f > 4 and f > b else near
        q = [(p + r) / 2 if r.any() else p for r in (near, far, strict)]
        self.paths = np.stack([p, *q])
        w = np.exp(self.log_weight - self.log_weight.max())
        return np.stack([p, (w / w.sum()) @ self.paths])

    def observe(self, token):
        y = self.paths[:, token]
        check((y > 0).all(), "dense reference underflow")
        self.log_weight += np.log(y)
        self.seen.append(token)


class _Meter:
    def __init__(self, index):
        self.index = index
        self.lookups = 0

    @property
    def position(self):
        return self.index.position

    def lookup(self):
        self.lookups += 1
        return self.index.lookup()

    def append(self, token):
        self.index.append(token)


def compare(net, queries=2):
    """Evaluate generated IDs on a caller-authenticated CPU F2 in the current precision."""
    import torch
    from dual_greedy.f2 import F2
    from reader_cost import calls

    class Capture(F2):
        projected = 0

        def emit(self):
            self.last = super().emit()
            self.projected += 1
            return self.last

    check(
        torch.get_num_threads() == 1 and type(queries) is int and queries in (1, 2),
        "expected one CPU thread and one or two queries",
    )
    prefix = [1] * 92
    prefix[12:32] = list(range(20))
    prefix[-16:] = prefix[12:28]
    forced = [16, 17]
    reader = Capture(net)
    reference = Dense(prefix, 64)
    trace = []
    nll_error = norm_error = 0.0
    misses = 0
    with torch.no_grad(), calls(net, queries) as work:
        session = Session(reader, prefix, start=64, targets=12)
        pre = work.copy()
        meter = session.guard.index = _Meter(session.guard.index)
        for i in range(12):
            step = (
                next(session.teacher_forced([forced[i]]))
                if i < len(forced)
                else next(session.generate(1))
            )
            p = reference.predict(reader.last)
            norm_error = max(norm_error, float(np.abs(p.sum(1) - 1).max()))
            misses += int(step.greedy != int(p[1].argmax()))
            if i == 4:
                first_base = int(p[0].argmax())
            reference.observe(step.id)
            nll_error = max(nll_error, float(np.abs(np.log(p[:, step.id]) + step.nll).max()))
            trace.append(step)
    check(
        meter.lookups == reader.projected == 12
        and reader.position == 104
        and work["query"] == queries * work["reader"]
        and work["reader"] - pre["reader"] == 2,
        "unexpected decode work",
    )
    # Independently commit the complete crossing block, including free-running
    # tokens. Compare the next native pointer readout separately from FP64.
    with torch.no_grad(), calls(net, queries):
        replay = Session(F2(net), prefix, start=64, targets=12)
        same = trace == list(replay.teacher_forced([s.id for s in trace]))
        ids = torch.tensor([reference.seen[:96]], dtype=torch.long)
        state = net.commit(ids[:, :64], seeds=42)
        state = net.commit(ids[:, 64:], state, seeds=42)
        native = net.predict(state, generate=False)[0][0].float()
        drift = abs(float(native.log_softmax(-1)[trace[4].id]) + trace[4].nll.base)
    return dict(
        queries=queries,
        prefix=len(prefix),
        forced=len(forced),
        generated=len(trace) - len(forced),
        prefill_queries=pre["query"],
        decode_queries=work["query"] - pre["query"],
        emissions=reader.projected,
        lookups=meter.lookups,
        logits=reader.vocab * reader.projected,
        peak_candidates=max(s.candidates for s in trace),
        candidates=sum(s.candidates for s in trace),
        pointer_steps=sum(s.pointer_ids > 0 for s in trace),
        lexical_steps=sum(s.lexical_ids > 0 for s in trace),
        admitted=sum(s.admitted for s in trace),
        greedy_mismatches=misses,
        max_dense_nats=nll_error,
        max_normalization_error=norm_error,
        native_after_commit_nats=drift,
        native_base_id_match=int(native.argmax()) == first_base,
        replay_equal=same,
    )
