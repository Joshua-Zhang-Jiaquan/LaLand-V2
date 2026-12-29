"""Synthetic development protocol regression tests. No held task or job access."""

from copy import deepcopy
import hashlib

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from data import sha
from evaluation import lexical as x, route_position as position, route_replay as replay
from evaluation.tests.test_linked import mock_parts
from evaluation.tests.test_development import shard


def tiny(method, copy, decoder="diffusion"):
    arch = pytest.importorskip("architecture")
    torch.manual_seed(123)
    return arch.build_model(
        arch.preset("tiny", retrieval=method, decoder=decoder, copy_dim=copy, supervision="none")
    ).eval()


@pytest.mark.parametrize("method", x.BUDGET)
@pytest.mark.parametrize("copy", (0, 64))
@torch.inference_mode()
def test_observer_matches_unmodified_scoring_and_reversed_page_reads(method, copy, monkeypatch):
    m = tiny(method, copy)
    text = np.random.default_rng(12).integers(0, 96, 512, dtype=np.uint32)
    anno = [dict(answer=(448, 452), evidence=[0, 128])]
    reference = x.linked.score_document(m, text, anno, "related", 72, True, head_off=bool(copy))[0]
    audit = x.score_document(m, text, anno, "related", 72, True, head_off=bool(copy))[0]
    assert all(audit[k] == v for k, v in reference.items())
    assert audit["candidate"] >= audit["shortlist"] >= audit["selected"]
    primary = x.dev.retrieval_row(m, text, 512, 0, 3)
    assert x.dev.retrieval_row(x._Observer(m), text, 512, 0, 3) == primary
    queries = []
    raw = x.linked._read

    def spy(m, state, seed, mode, pair):
        queries.append((mode, pair))
        return raw(m, state, seed, mode, pair)

    monkeypatch.setattr(x.linked, "_read", spy)
    row = position.score_case(m, text, 0, 3, x._Observer, n=512)
    assert row["identity"]["source"] == primary["source"]
    scores = row["scores"]["original"]
    assert scores["live"]["first_nll"] == primary["nll"]
    assert scores["live"]["exact"] == primary["exact"]
    assert ("forced_first_head_off" in scores) == bool(copy)
    assert len(queries) == 6 and queries[:3] == queries[3:]
    assert queries[0] == ("learned", None)
    assert queries[1][1] == queries[2][1][::-1]
    assert queries[1][1][0] == row["identity"]["page"]


@pytest.mark.parametrize("decoder", ("ar", "diffusion"))
@torch.inference_mode()
def test_lexical_suffix_matches_independent_next_token_prefixes(decoder):
    model = tiny("lexical", 64, decoder)
    text = torch.randint(96, (1, 256))
    scored = x.dev.score_suffix(x._Observer(model), text, suffix=64, head_off=True)[0]
    losses = {True: [], False: []}
    for cut in (192, 224):
        state = model.commit(text[:, :cut])
        original = state.index.clone()
        for j in range(32):
            for active in (True, False):
                logits = model.predict(
                    state,
                    prefix=text[:, cut : cut + j],
                    generate=False,
                    diagnostics={"no_copy": not active},
                )[0]
                losses[active].append(F.cross_entropy(logits, text[:, cut + j]))
        assert torch.equal(state.index, original)
    for active, key in ((True, "nll"), (False, "head_off_nll")):
        assert scored[key] == pytest.approx(float(torch.stack(losses[active]).mean()), abs=2e-5)


def test_layout_reuses_background_and_balances_offsets():
    doc = np.random.default_rng(8).integers(0, 96, 16384, dtype=np.uint32)
    for d in (0, 1):
        shifts = []
        for j in range(20):
            identity, (a, b), target = position.layouts(doc, d, j)
            source, answers, p = x.dev.probe(doc, 16384, j, 4200 + d * 100 + j)
            k = identity["offset"]
            shifts.append(k)
            assert np.array_equal(a, source[0]) and np.array_equal(a[-8:], b[-8:])
            assert np.array_equal(a[p : p + 12], b[p + k : p + k + 12])
            assert np.array_equal(b[: p + k], source[1, : p + k]) and np.array_equal(
                b[p + k + 12 :], source[1, p + k + 12 :]
            )
            assert np.array_equal(target, answers[0])
        assert [shifts.count(k) for k in range(1, 5)] == [5] * 4


def test_route_rejects_fake_slots_and_future_pages():
    def pad(values, n):
        return torch.tensor([[values + [-1] * (n - len(values))]])

    diag = dict(
        candidates=pad([2, 10, 3], 62),
        shortlist=pad([2, 10, 3], 16),
        selected=pad([2, 10], 2),
        regions=pad([0, 1], 4),
    )
    x._route("lexical", diag, [2, 10], 12)
    for patch in (
        dict(regions=pad([1], 4)),
        dict(candidates=pad([2, 10, 3, 11], 62)),
        dict(candidates=pad([2, 2, 10, 3], 62)),
        dict(selected=pad([10, 2], 2)),
        dict(shortlist=pad([2, 10, 5], 16)),
    ):
        with pytest.raises(ValueError):
            x._route("lexical", dict(diag, **patch), [2, 10], 12)


def fake_shard(method, monkeypatch, dev):
    p = mock_parts()
    docs = [r for pair in zip(p[0]["records"], p[1]["records"], strict=True) for r in pair]
    monkeypatch.setattr(x.linked, "BINDINGS", x.linked._commitment(docs))
    for doc in docs:
        for r in doc["answers"]:
            task = doc["task"]
            r.update(
                candidate=r["pages"],
                valid_candidates=8,
                first_required=1,
                first_evidence=1,
                reply_first=None if task == "math" else int(task != "related"),
                stale_first=0 if task == "update" else None,
            )
    header = dict(routing_protocol=x.VERSION, routing=method, region_metric=x.REGION[method])
    linked = dict(p[0], world=1, records=docs, **header)
    language = dict(shard(), **header)
    rows = []
    for trial in language["trials"]:
        d = x.dev.DOMAINS.index(trial["domain"])
        j = trial["id"]
        ident = position.layouts(dev[d, j], d, j)[0]
        trial.update(source=ident["source"], valid_candidates=8)
        scores = {}
        for label in position.LAYOUTS:
            scores[label] = dict(candidate=1, shortlist=1, hit=0, reply_first=0)
            for mode in position.MODES:
                scores[label][mode] = dict(
                    first=trial["first"],
                    exact=trial["exact"],
                    first_nll=2.0,
                    causal_nll=3.0 + int(label == "shifted"),
                    masked_nll=2.0 + int(mode == "forced_second"),
                )
        rows.append(dict(identity=ident, scores=scores))
    return dict(linked=linked, language=language, position=rows)


def fake_run(out, method, monkeypatch, panel):
    part = fake_shard(method, monkeypatch, panel)
    out.mkdir()
    checkpoint = dict(
        model="research",
        sha256=hashlib.sha256(method.encode()).hexdigest(),
        observer=x.observer_id(),
        route_evaluator=x.source_id(),
        evaluator=x.frozen.source_id(),
        retrieval=method,
        copy_dim=0,
        step=128,
        positions=67108864,
        seed=42,
    )
    entry = x._publish(out / "000", checkpoint, [part], dict(world=1, precision="fp32"))
    index = dict(
        split="development",
        entries=[entry],
        oracle=True,
        head_off_requested=False,
        language=True,
        retrieve=True,
        position=True,
    )
    files = x.frozen._write(out, {"index.json": index})
    files["000/complete.json"] = entry["complete"]
    x.frozen._complete(out, files)
    return sha(out / "complete.json")


def test_readback_and_matched_coverage_for_all_three(tmp_path, monkeypatch):
    panel = np.random.default_rng(5).integers(0, 96, (2, 20, 16384), dtype=np.uint32)
    monkeypatch.setattr(position.dev, "panel", lambda unused: panel)
    runs = []
    for method in x.BUDGET:
        out = tmp_path / method
        pin = fake_run(out, method, monkeypatch, panel)
        runs.extend(replay.readback(out, pin, data=tmp_path))
    result = replay.matched(runs)
    assert result["paired"]["lexical_minus_indexed"]["all_candidate"]["ci95"] == [0.0, 0.0]
    for packet, data in runs:
        c = packet["linked"]["coverage"]
        assert c["overall"]["all_queries"]["candidate"]["all_required"] == 512
        assert c["overall"]["all_queries"]["selected"]["all_required"] == 256
        assert c["overall"]["first_query"]["queries"] == 32
        assert c["tasks"]["math"]["all_queries"]["reply_first"]["hits"] is None
        assert c["tasks"]["related"]["all_queries"]["reply_first"]["hits"] == 0
        shift = packet["posthoc"]["paired"]
        assert shift["shifted_minus_original_live"]["causal_nll"]["ci95"] == [1.0, 1.0]
        assert shift["original_second_minus_first"]["masked_nll"]["estimate"] == 1.0
    corrupt = deepcopy(runs[0][1])
    corrupt["posthoc"][0]["scores"]["original"]["live"]["first_nll"] = 3.0
    with pytest.raises(ValueError, match="primary replay"):
        replay.recompute(runs[0][0], corrupt)
    bad = deepcopy(runs)
    bad[1][0]["checkpoint"]["step"] += 1
    with pytest.raises(ValueError, match="unmatched"):
        replay.matched(bad)
    (out / "000/rows.json").write_text("{}")
    with pytest.raises(ValueError, match="changed scoring"):
        replay.readback(out, pin)
