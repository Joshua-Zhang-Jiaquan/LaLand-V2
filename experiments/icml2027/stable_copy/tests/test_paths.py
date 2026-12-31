import pytest
import torch
import numpy as np

from architecture.copy_read import CopyHead
from copy_numerics.tests.test_check import Stub, CopyRead
from copy_state.extract import gather
from stable_copy import normalize, combine, evaluate_tile, errors, LIMIT
from stable_copy.protocol import parse, original, summarize, resolve


@pytest.mark.parametrize("size", [1, 31, 1024, 1025, 248070])
def test_two_level(size):
    g = torch.Generator(device="cpu").manual_seed(42)
    logits = torch.randn(5, size, generator=g)
    logits[0].fill_(10000)
    logits[1] += 10000
    logits[2] -= 10000
    logits[3, 0] = 25.0
    logits[4, -1] = 30.0
    y = normalize(logits)
    assert float((y.double() - logits.double().log_softmax(-1)).abs().max()) < LIMIT
    assert y.double().logsumexp(-1).abs().max() < 2e-6


def test_rare_and_duplicate_support():
    size = 248070
    scores = torch.zeros(4, size)
    scores[:, 1] = 15
    scores[:, 5] = -40
    scores[:, -1] = -60
    ids = torch.tensor([[[1, 1, 5]]])
    read = CopyRead(ids, None, torch.ones_like(ids, dtype=torch.bool))
    truth = torch.tensor([1, 3, 5, size - 1]).view(1, 1, 4)
    select = torch.ones_like(truth, dtype=torch.bool)
    head = Stub()
    exact, vocab, dense, old = evaluate_tile(
        head, scores, None, read, select, truth.ravel()
    )
    ref = gather(head.terms(None, read), read, truth, exact.view_as(truth)).cost
    sparse = head.loss(None, read, truth, -vocab.view_as(truth)).double()
    result = errors(ref, sparse, dense.view_as(truth), old.view_as(truth))
    assert summarize([result])["eligible"]
    pmf = combine(head, scores, None, read, select).double().exp()
    literal = scores.double().softmax(-1) * 0.6
    literal[:, 1] += 0.24
    literal[:, 5] += 0.16
    torch.testing.assert_close(pmf, literal, atol=1e-9, rtol=1e-5)
    assert head.combine.__func__ is CopyHead.combine
    assert combine.__globals__["F"].log_softmax is normalize
    assert CopyHead.combine.__globals__["F"].log_softmax is not normalize


def test_report_failed_observation_without_fit(monkeypatch):
    meta = dict(
        original=0.0004, target=0.0003, dense=0.0, mutual=0.0003, original_exceedances=1
    )
    vals = np.zeros((3, 8, 32), dtype="<f8")
    packet = dict(reference=original.pack(5, vals, 0.0003), diagnostic=meta)
    data, diag = parse(5, packet, [], {})
    assert np.array_equal(vals, data)
    monkeypatch.setattr(
        original, "analyze", lambda *_: pytest.fail("failed numerical gate fit")
    )
    output = resolve([(data, diag)] * 512, {}, "0" * 64)
    assert output["results"] is None and not output["eligible_audit"]
    assert output["numerical"]["all"]["original_exceedances"] == 512
    with pytest.raises(ValueError):
        parse(6, packet, [], {})
    with pytest.raises(ValueError):
        summarize([dict(meta, original_exceedances=0)])


def test_strict_qualification():
    d = dict(
        original=0.00021, target=LIMIT, dense=0.0, mutual=LIMIT, original_exceedances=1
    )
    assert summarize([d])["eligible"]
    assert not summarize([dict(d, dense=LIMIT + 1e-10)])["eligible"]
    with pytest.raises(ValueError):
        normalize(torch.ones(3, dtype=torch.float32))
    with pytest.raises(ValueError):
        normalize(torch.tensor([[float("nan")]]))
