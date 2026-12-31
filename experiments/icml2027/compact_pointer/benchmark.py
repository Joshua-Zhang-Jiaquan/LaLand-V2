"""Private CPU alternate-only timings. Values are nanoseconds, with full first on even trials."""

from functools import partial
from time import perf_counter_ns
from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from donor_65.members import require
from scope_mix import observation as original

from . import rebuild as compact


def _compare(reference, trial, changed):
    """Compare all blocks once. Only floating-point entries on changed blocks get tolerance."""
    require(
        reference.shape == trial.shape
        and reference.shape[:2] == changed.shape
        and reference.dtype == trial.dtype
        and torch.isfinite(reference).all()
        and torch.isfinite(trial).all(),
        "incompatible or nonfinite pointer field",
    )
    error = (trial.double() - reference.double()).abs()
    different = trial != reference
    bad = different
    if reference.is_floating_point():
        bad = different.clone()
        bad[changed] = error[changed] > (2e-6 + 1e-5 * reference[changed].double().abs())
    return dict(
        elements=trial.numel(),
        different=int(different.sum()),
        violations=int(bad.sum()),
        max_absolute=float(error.max()),
    )


def _pairs(full, fast, row):
    """One warmup per implementation, then six matched repeats. Validate after timing."""
    expected, candidate = full(), fast()
    variants = ((full, row["full_ns"], expected), (fast, row["compact_ns"], candidate))
    collected = []
    for repeat in range(6):
        for call, durations, warm in variants if repeat % 2 == 0 else reversed(variants):
            start = perf_counter_ns()
            address = call()
            elapsed = perf_counter_ns() - start
            require(type(elapsed) is int and elapsed > 0, "clock must advance")
            durations.append(elapsed)
            collected.append((address, warm))
            del address
    for actual, warm in collected:
        require(
            all(torch.equal(x, y) for x, y in zip(actual, warm, strict=True)),
            "nondeterministic timed rebuild",
        )
    return expected, candidate


class _Pointer:
    trace = staticmethod(original.ptr.trace)
    Evidence = original.ptr.Evidence

    def __init__(self, length, row):
        self.positions = (length - original.TARGETS) // 16 + 2 * torch.arange(8)
        self.row = row
        self.calls = 0

    def rebuild(self, net, carry, pages, recent, streams):
        self.calls += 1
        if self.calls == 1:
            # The original observer checks every field against the actual native bank.
            self.context = net, carry, recent, streams
            self.pages = pages
            self.primary = original.ptr.rebuild(net, carry, pages, recent, streams)
            return self.primary
        require(
            self.calls == 2
            and all(
                a is b for a, b in zip(self.context, (net, carry, recent, streams), strict=True)
            )
            and (pages != self.pages).any(),
            "unexpected alternate rebuild",
        )
        fast = partial(
            compact, net, carry, self.pages, pages, self.primary, streams, positions=self.positions
        )
        if self.row is None:  # Untimed causal mutation.
            return fast()
        full = partial(original.ptr.rebuild, net, carry, pages, recent, streams)
        expected, self.candidate = _pairs(full, fast, self.row)
        # Validate the original comparator before swapping in the compact scores.
        return expected


def _score(rows, net, view, prefix, tail, audit):
    row = dict(changed=0, full_ns=[], compact_ns=[], fields={})
    visits = 0
    baseline = None

    def observe(model, x, past, span):
        nonlocal visits, baseline
        visits += 1
        proxy = _Pointer(x.size(1), row if visits == 1 else None)
        obj = bind(original.observe, ptr=proxy)(model, x, past, span)
        changed = obj.redirected
        require(proxy.calls == 1 + int(changed.any()), "alternate trace coverage")
        if visits != 1 or not changed.any():
            return obj
        row["changed"] = int(changed.sum())
        second = proxy.candidate
        for name, a, b in zip(second._fields, obj.second, second, strict=True):
            row["fields"][name] = _compare(a, b, changed)
        baseline = model.copy_head.terms(obj.alternate, obj.second)
        body = obj.main[..., : model.cfg.d_model]
        alignment = model.copy_head.adjustment(body, second.recent, obj.labels, second)
        alternate = torch.cat([body, alignment], -1)
        require(
            torch.equal(obj.main[~changed], alternate[~changed]), "unchanged hidden state moved"
        )
        return obj._replace(alternate=alternate, second=second)

    def full_terms(head, obj):
        a, b = original.scoring.full_terms(head, obj)
        if baseline is not None:
            for name, x, y in zip(b._fields, baseline, b, strict=True):
                row["fields"][name] = _compare(x, y, obj.redirected)
        return a, b

    scoring = SimpleNamespace(
        traffic=original.scoring.traffic,
        scores=original.scoring.scores,
        audit_one=original.scoring.audit_one,
        full_terms=full_terms,
    )
    score = bind(original.score, observe=observe, scoring=scoring)
    raw = score(net, view, prefix, tail, audit)
    require(
        visits == 1 + int(audit) and len(row["fields"]) == (8 if row["changed"] else 0),
        "incomplete measured view",
    )
    rows.append(row)
    return raw


@torch.inference_mode()
def measure(net, ids, prior, ordered, *, audit=False):
    """Return the original three outputs for compact scores, plus a private timing witness.

    Views follow (destination, exchange) order (0,0), (1,1), (1,0), (0,1).
    Histories with zero changes perform neither alternate and have empty timing lists.
    A failed numerical comparison preserves the compact scores for inspection.
    No speed estimate is made. Keep the caller's original CPU autocast context.
    """
    require(type(audit) is bool and torch.get_num_threads() == 1, "single CPU thread required")
    rows = []
    run = bind(original.measure.__wrapped__, score=partial(_score, rows))
    tail = 4096 if ids.shape == (2, 12288) else original.SHORT
    raw, masks, audits = run(net, ids, prior, ordered, tail=tail, audit=audit)
    require(
        [r["changed"] for r in rows]
        == [int(masks[i, j].sum()) for i, j in ((0, 0), (1, 1), (1, 0), (0, 1))],
        "unexpected view order",
    )
    passed = all(f["violations"] == 0 for r in rows for f in r["fields"].values())
    return raw, masks, audits, dict(passed=passed, views=rows)
