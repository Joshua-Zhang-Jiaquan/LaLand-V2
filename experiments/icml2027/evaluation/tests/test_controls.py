from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from evaluation import controls as c
from evaluation.tests.test_development import shard
from evaluation.tests.test_linked import mock_parts


class Toy:
    """A shifted causal stub for integration tests only."""

    def __init__(self, family):
        self.cfg = SimpleNamespace(family=family, decoder="ar", text_vocab=96, max_seq=16384)
        self.bos = torch.zeros(1)
        self.training = False

    def commit(self, x, state=None):
        return x[:, -1:]

    def hidden_causal(self, x, state=None):
        prev = torch.cat((state, x[:, :-1]), 1)
        return F.one_hot((prev + 1) % 96, 96).float(), x[:, -1:]

    def logits(self, h):
        return h

    def predict(self, state, seed=42, prefix=None, generate=False, diagnostics=None):
        last = state if prefix is None or prefix.size(1) == 0 else prefix[:, -1:]
        if diagnostics is not None and self.cfg.family in c.ROUTED:
            diagnostics.update(
                regions=torch.tensor([[[0, 1, 2, 3]]]),
                shortlist=torch.tensor([[[0, 1]]]),
                candidates=torch.tensor([[[0, 1, 2]]]),
            )
        return (
            self.logits(F.one_hot((last[:, 0] + 1) % 96, 96).float()),
            None,
            torch.tensor([[0, 1]]),
            torch.tensor(0.0),
        )


@pytest.mark.parametrize("family", c.UNROUTED + c.ROUTED)
def test_clean_generation_and_display(family):
    m = Toy(family)
    seq = torch.arange(512)[None] % 96
    suffix = c.score_suffix(m, seq)[0]
    assert suffix["accuracy"] == 1 and suffix["first_accuracy"] == 1
    doc = np.random.default_rng(10).integers(96, size=1024, dtype="<u4")
    r = c._retrieval(m, doc, 1024, 0, 0)
    assert all((r[k] is None) == (family in c.UNROUTED) for k in c.ROUTE_FIELDS)
    ann = [dict(answer=(448, 452), evidence=[0, 128])]
    answer = c.score_document(m, seq[0].numpy(), ann, "update", 125)[0]
    assert answer["learned"]["exact"] == 1 and answer["learned"]["first"] == 1
    assert (answer["region"] is None) == (family in c.UNROUTED)


@pytest.mark.parametrize("family", c.UNROUTED + c.ROUTED)
def test_unavailable_routes_do_not_remove_language_or_answer_gates(family):
    part = shard("ar")
    part.update(family=family, region_metric=c._metric(family))
    if family in c.UNROUTED:
        for r in part["trials"]:
            r.update(dict.fromkeys(c.ROUTE_FIELDS))
    report = c.aggregate([part])
    assert c.gate(report, report)
    assert report["routing_available"] == (family in c.ROUTED)
    bad = deepcopy(report)
    bad["domains"]["english"]["net"] = 1
    assert not c.gate(bad, report)
    bad = deepcopy(report)
    bad["domains"]["math"]["short"]["nll"] *= 1.03
    assert not c.gate(bad, report)
    bad = deepcopy(report)
    if family in c.ROUTED:
        bad["domains"]["chinese"]["region_hit"] = 13
        assert not c.gate(bad, report)
    else:
        assert bad["domains"]["english"]["region_hit"] is None
        bad["domains"]["english"]["region_hit"] = 20
        with pytest.raises(ValueError):
            c.gate(bad, report)


def test_no_fake_unrouted_linked_metrics(monkeypatch):
    parts = mock_parts()
    docs = [
        doc for pair in zip(parts[0]["records"], parts[1]["records"], strict=True) for doc in pair
    ]
    monkeypatch.setattr(c.linked, "BINDINGS", c.linked._commitment(docs))
    for p in parts:
        p.update(family="linear", decoder="ar", region_metric="unavailable", oracle=False)
        for doc in p["records"]:
            for r in doc["answers"]:
                r.update(selected=None, shortlist=None, region=None, stale_page=None)
                del r["learned"]["masked_nll"], r["oracle"], r["wrong"]
    summary = c.linked_aggregate(parts)
    assert summary["overall"]["page_recall"] is None and not summary["routing_available"]
    assert summary["overall"]["learned"]["causal_nll"] == 2.0


@pytest.mark.parametrize("family", c.UNROUTED + c.ROUTED)
@torch.inference_mode()
def test_live_model_control_consistency(family):
    controls = pytest.importorskip("controls")
    torch.manual_seed(31)
    m = controls.build_model(controls.preset("tiny", family=family)).eval()
    text = torch.randint(96, (1, 256))
    scores = c.score_suffix(m, text, suffix=32)[0]
    state = m.commit(text[:, :224])
    actual, y, pages, _ = m.predict(state, seed=321)
    generated, first, route = c._next(m, state, 321)
    torch.testing.assert_close(first, actual)
    assert generated.tolist() == y[0, :4].tolist()
    if family in c.ROUTED:
        assert route["pages"] == [i for i in pages[0].tolist() if i >= 0]
    else:
        assert not route
    expected = F.cross_entropy(actual, text[:, 224]).item()
    assert scores["first"] == pytest.approx(expected, rel=1e-5)
    answers = c.score_document(
        m, text[0].numpy(), [dict(answer=(224, 228), evidence=[0, 128])], "related", 321
    )[0]
    assert answers["learned"]["first_nll"] == pytest.approx(expected, rel=1e-5)
    h, _ = m.hidden_causal(text[:, 224:228], state)
    nll = F.cross_entropy(m.logits(h[0]), text[0, 224:228]).item()
    assert answers["learned"]["causal_nll"] == pytest.approx(nll, rel=1e-5)


def test_independent_memory_report_explicitly_marks_missing_routes():
    from evaluation import long_context as context
    from evaluation.tests.test_decision import fixture

    pairs, kwargs = fixture()
    rows = pairs["positions"][0]["control"]["memory"]
    for row in rows:
        row.update(dict.fromkeys(context.ROUTING))
        row.update(region_metric="unavailable")
    report = context.aggregate(rows, kwargs["manifest"])
    assert report["region_metric"] == "unavailable"
    assert report["overall"]["hit"] is None and report["overall"]["region_hit"] is None
    assert report["overall"]["net_exact"] == 0.0
    rows[0]["hit"] = 1
    with pytest.raises(ValueError):
        context.aggregate(rows, kwargs["manifest"])
