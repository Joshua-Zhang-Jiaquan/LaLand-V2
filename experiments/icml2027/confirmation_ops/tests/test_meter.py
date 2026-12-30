"""Compute identities for real CPU ops, independent of the cluster or training release."""

from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention
from training import execution
from confirmation_ops import matrix_meter as meter, work_totals as sums
from long_training import contract as c


def test_forward_backward_counts_match_aten_observer_without_changing_gradients():
    torch.manual_seed(107)
    a, b, bias = (torch.randn(*shape, requires_grad=True) for shape in [(5, 7), (7, 9), (9,)])
    x, y = (torch.randn(*shape, requires_grad=True) for shape in [(3, 2, 4), (3, 4, 6)])

    def run():
        z = torch.addmm(bias, a, b).sum() + torch.bmm(x, y).mean()
        return torch.autograd.grad(z, [a, b, bias, x, y])

    ref = run()
    table = {"forward_and_backward": {}}
    with execution.Ops(table, "forward_and_backward"):
        native = run()
    with meter.Meter() as obs:
        actual = run()
    assert obs.total == 3 * 2 * (5 * 7 * 9 + 3 * 2 * 4 * 6)
    assert obs.total == execution.reduce_ops([dict(ops=table)])["total"]["matrix_flops"]
    assert all(
        torch.equal(u, v) and torch.equal(v, w) for u, v, w in zip(native, ref, actual, strict=True)
    )


@pytest.mark.parametrize("causal", [True, False])
def test_fused_attention_meter_matches_native_reference(causal):
    q, k, v = (torch.randn(2, 3, 11, 8, requires_grad=True) for _ in range(3))

    def run():
        return torch.autograd.grad(
            scaled_dot_product_attention(q, k, v, is_causal=causal).sum(), [q, k, v]
        )

    table = {"attention": {}}
    with execution.Ops(table, "attention"):
        ref = run()
    with meter.Meter() as obs:
        result = run()
    assert obs.total == execution.reduce_ops([dict(ops=table)])["total"]["matrix_flops"] > 0
    assert all(torch.equal(x, y) for x, y in zip(ref, result, strict=True))


def counts(replay=False):
    return meter.combine([(i, i + 1, i + 2 if replay else None) for i in range(8)], replay)


def test_dual_counter_rank_replay_and_malformed_updates():
    assert sums._increment(counts(), []) == (36, 0)
    sampled = list(range(2, 10))
    assert sums._increment(counts(True), sampled) == (36, 44)
    for bad in [True, -1, 0, 1.5, float("nan")]:
        row = counts()
        row["retained"][0] = bad
        with pytest.raises(ValueError):
            sums._increment(row, [])
    for row, expected in [(counts(True), []), (counts(), sampled), (dict(counts(), x=1), [])]:
        with pytest.raises(ValueError):
            sums._increment(row, expected)
    for parts in [
        [(0, 1, None)] * 8,
        [(i, 1, 1) for i in range(8)],
        [(i, 1, None) for i in range(7)],
    ]:
        with pytest.raises(ValueError):
            meter.combine(parts, False)


def example(mp):
    steps = ((0, 16384, 32), (0, 16384, 32), (0, 15936, 16), (1, 65536, 32), (1, 65536, 32))
    mp.setattr(sums.config, "STEPS", steps)
    addresses = [c.digest(k) for k in range(5)]
    samples = {i: (addresses[i - 1], list(range(2, 10))) for i in (2, 5)}
    n = 0
    lines = []
    for i, (stage, width, batch) in enumerate(steps, 1):
        n += width * batch
        row = dict(
            step=i,
            stage=stage,
            width=width,
            batch=batch,
            tokens=n,
            input_sha256=addresses[i - 1],
            hours=i / 3,
            matrix_work=counts(i in samples),
        )
        lines.append(c.canonical(row).rstrip() + b"\n")
    ends = {i: sha256(b"".join(lines[:i])).hexdigest() for i in (3, 5)}
    return lines, addresses, samples, ends, 3, n


def test_includes_alignment_prefix_and_separate_replay_at_both_endpoints(monkeypatch):
    final, match, stages = sums._sum(*example(monkeypatch))
    assert final == 5 * 36 + 2 * 44 and match["matrix_flops"] == 3 * 36 + 44
    assert match["positions"] == 2 * 16384 * 32 + 15936 * 16
    assert [x["sampled"] for x in stages] == [44, 44]
    assert [x["retained"] for x in stages] == [108, 72]


@pytest.mark.parametrize(
    "defect",
    ["rank", "prefix", "address", "alignment", "hours", "sample", "missing", "extra", "duplicate"],
)
def test_history_mutations_fail_closed(monkeypatch, defect):
    args = example(monkeypatch)
    lines, addresses, samples, ends, _, _ = args
    if defect == "rank":
        row = sums._json(lines[0])
        row["matrix_work"]["retained"][2] += 1
        lines[0] = c.canonical(row).rstrip() + b"\n"
    elif defect == "prefix":
        ends[3] = ends[5]
    elif defect == "address":
        addresses[0] = addresses[1]
    elif defect == "alignment":
        lines[2] = lines[2].replace(b"15936", b"16384")
    elif defect == "hours":
        lines[0] = lines[0].replace(b"0.3333333333333333", b"1.0")
    elif defect == "sample":
        samples[2][1][0] += 1
    elif defect == "missing":
        lines.pop()
    elif defect == "extra":
        lines.append(lines[-1])
    else:
        lines[1] = b'{"step":2,' + lines[1][1:]
    with pytest.raises(ValueError):
        sums._sum(*args)


def test_meter_override_cannot_skip_replay(monkeypatch):
    from confirmation_ops import metered
    from confirmation_training.worker import Worker

    worker = object.__new__(metered.ObservedWorker)
    worker.rank = 0
    worker.recipe = SimpleNamespace(model="research")
    worker.s = SimpleNamespace(replay=2)

    def exercise(self, step, data, begin, trace=None):
        with execution.section(trace, "forward"):
            torch.mm(torch.ones(3, 6), torch.ones(6, 4))
        return dict(step=step)

    monkeypatch.setattr(Worker, "advance", exercise)
    monkeypatch.setattr(metered.train, "gather", lambda item: [(i, *item[1:]) for i in range(8)])
    assert worker.advance(1, None, None)["matrix_work"]["retained"] == [144] * 8
    with pytest.raises(ValueError):
        worker.advance(2, None, None)
    observed = worker.advance(2, None, None, execution.Trace(torch.device("cpu")))
    assert "matrix_work" not in observed and worker.pending == 144
    retained = worker.advance(2, None, None)
    assert retained["matrix_work"]["sampled"] == [144] * 8 and worker.pending is None
