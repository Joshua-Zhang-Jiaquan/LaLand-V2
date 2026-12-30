"""Generated data only. Check the original paired batch and a separate direct execution."""

import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from chain_dev import mix
from chain_transfer import selector
import shared_reader
from shared_reader.tests.test_shared import autocast
from signature_dev.decisions import Observer
from signature_gate import core
from route_switch import causal, runtime
from route_switch.tests.test_runtime import source
from route_switch.tests.test_text import fixture


def _panels(monkeypatch, docs):
    native, protected, traces = fixture()
    for n in (4096, 16384):
        for i, doc in enumerate(docs):
            for packet in (native, protected):
                packet[str(n)][i].update(
                    fingerprint=causal.dev._digest(doc[-n:]), suffix=causal.dev._digest(doc[-256:])
                )
    monkeypatch.setattr(
        causal.protocol, "inputs", lambda root, kind: iter([("text", (docs, 0, 0))])
    )
    return native, protected, traces


@torch.inference_mode()
def test_real_tiny_two_row_order_and_separate_one_row_drift(monkeypatch):
    (model, reader, _, gate), tokens = source()
    docs = np.random.default_rng(123).integers(48, 96, (2, 16384), dtype="<u4")
    docs[1, -768:] = tokens[0, :768].numpy()
    native, protected, traces = _panels(monkeypatch, docs)
    # Construct an artificial lookup with exactly one eligible occurrence in row two.
    items = [item for doc in docs for item in mix.language_pairs(doc[-4096:])[0]]
    keys = [core.vector(row) for row in selector.features(mix.collect(items)).long().tolist()]
    unique = next(k for k in keys[8:] if keys.count(k) == 1)
    signature = core.Model([1] + [0] * 16, [[unique.hex(), 5, 6, 1]])
    observer = Observer(reader, signature, gate)
    recorded = []
    original = shared_reader.Ready.causal

    def reference(ready, gold):
        base, mixed = original(ready, gold)
        recorded.append((base[1].sum(-1).tolist(), mixed[1].sum(-1).tolist()))
        return base, mixed

    with autocast(True), patch.object(shared_reader.Ready, "causal", reference):
        native["4096"][:2] = shared_reader.language(model, reader, docs, 4096, route="native")
        protected["4096"][:2] = shared_reader.language(
            model, observer, docs, 4096, route="protected"
        )
    traces[0] = observer.traces[0]
    observer.traces = traces
    flags = [d.lookup for d in traces[0][3]]
    assert flags.count(True) == 1 and flags.index(True) >= 8
    replay = causal.Replay(model, None, observer, native, protected)
    with pytest.raises(ValueError, match="incomplete"):
        replay.summary()
    with pytest.raises(ValueError, match="autocast"):
        replay(4096, 1)
    with autocast(True):
        # An error in the other document must halt the matched parent replay.
        pair = native["4096"][0]["pairs"][0]
        pair.reverse()
        with pytest.raises(ValueError, match="parent pages"):
            replay(4096, 1)
        pair.reverse()
    measured = []
    direct = runtime.Ready.causal

    def shifted(ready, gold):
        # Simulate detectable one-row drift at an inactive slot only.
        result = direct(ready, gold).clone()
        result[0, 2, 18] += 0.125
        measured.extend(result[0].sum(-1).tolist())
        return result

    with autocast(True), patch.object(runtime.Ready, "causal", shifted):
        result = replay(4096, 1)
        with pytest.raises(ValueError, match="unexpected replay"):
            replay(4096, 1)
    assert result == dict(
        lexical_neural=recorded[0][0],
        protected_neural=recorded[1][0],
        protected_copy=recorded[1][1],
    )
    joint = [
        result["protected_copy" if keep else "lexical_neural"][i]
        for i, keep in enumerate(flags[8:])
    ]
    summary = replay.summary()
    assert summary["max_block_nll_error"] == max(
        abs(x - y) for x, y in zip(joint, measured, strict=True)
    )
    assert summary["max_document_nll_error"] == abs(math.fsum(joint) - math.fsum(measured))
    assert summary["max_parent_nll_error"] <= 1e-7
    assert summary["mixed_documents"] == summary["parent_batches"] == 1
    assert summary["parent_route_documents"] == 4 and summary["parent_totals_checked"] == 12
    assert summary["parent_blocks"] == 32 and summary["one_row_blocks"] == 8
    work = summary["work"]
    assert work["bank_preparations"] == 1 and work["prepared_blocks"] == 8
    assert work["accepted"] == 1 and work["declined"] == 7
    assert work["key_pages"] == work["value_pages"] == 24
    assert work["gate_visible_pages"] == 8 and work["gate_id_pages"] == 16
    assert work["causal_slots"] == 256 and work["mixed_causal_slots"] == 4
    assert work["peak_per_row_raw_used_bytes"] == 4096 * 4
    assert len(observer.traces) == 256
    assert causal.dev._digest(docs[1]) not in json.dumps(summary, allow_nan=False)


def test_reject_any_unpaired_totals_or_changed_inactive_slots():
    base = torch.ones((2, 8, 32), dtype=torch.float64)
    mixed = base.clone()
    mixed[:, :, :4] += 0.25
    records = [dict(native_nll=256.0, mixed_nll=264.0, inactive_nll=224.0) for _ in range(2)]
    assert causal._verify_totals(base, mixed, records) == 0
    for row in records:
        for key, value in row.items():
            row[key] = value + 1e-6
            with pytest.raises(ValueError, match="score mismatch"):
                causal._verify_totals(base, mixed, records)
            row[key] = value
    mixed[0, 0, 4] += 0.25
    mixed[0, 1, 4] -= 0.25
    with pytest.raises(ValueError, match="inactive"):
        causal._verify_totals(base, mixed, records)


def test_reject_changed_context_or_requested_row_before_model(monkeypatch):
    docs = np.zeros((2, 16384), dtype="<u4")
    native, protected, traces = _panels(monkeypatch, docs)
    traces[0][3][9].lookup = True
    observer = SimpleNamespace(traces=traces)
    replay = causal.Replay(None, None, observer, native, protected)
    with torch.inference_mode(), autocast(True):
        for key in ((4096, 0), (4096, True), (16384, 1), ("4096", 1)):
            with pytest.raises(ValueError, match="unexpected replay"):
                replay(*key)
        # Also verify the longer source outside the requested 4K window.
        docs[0, 0] = 70
        with pytest.raises(ValueError, match="changed input"):
            replay(4096, 1)
        docs[0, 0] = 0
        protected["4096"][1]["suffix"] = "unpaired"
        with pytest.raises(ValueError, match="changed input"):
            replay(4096, 1)
    with pytest.raises(ValueError, match="incomplete"):
        replay.summary()
