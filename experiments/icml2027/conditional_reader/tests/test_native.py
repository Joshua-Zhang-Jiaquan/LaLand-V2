"""Generated-only parity with the unchanged checkpoint code and scoring functions."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils._pytree import tree_flatten

from architecture import build_model, preset, memory, routing
from bridge_probe.conditional import ConditionalIndex
from evaluation import development as dev, linked
from conditional_reader import native, panel


def inputs():
    torch.manual_seed(8434)
    model = build_model(preset("tiny", retrieval="lexical", supervision="none", copy_dim=64)).eval()
    tokens = np.random.default_rng(8).integers(48, 96, size=1024, dtype="<u4")
    tokens[:16] = np.arange(16)
    tokens[128:140] = np.arange(8, 20)
    tokens[504:512] = np.arange(8)
    tokens[512:516] = np.arange(16, 20)
    return model, tokens


@pytest.mark.parametrize("bf16", [False, True])
@torch.inference_mode()
def test_native_reveal_and_frozen_linked_metrics_both_pairs(bf16):
    m, x = inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        state = m.commit(dev._tensor(m, x[None, :512]))
        archive = [t for t in tree_flatten(state)[0] if torch.is_tensor(t)]
        saved = [t.clone() for t in archive]
        idx = ConditionalIndex().extend(x[:512])
        with (
            patch.object(m, "prepare", wraps=m.prepare) as prepare,
            patch.object(memory, "partition", wraps=memory.partition) as partition,
            patch.object(m.copy_head, "prepare", wraps=m.copy_head.prepare) as copy,
            patch.object(m, "denoise", wraps=m.denoise) as reveal,
        ):
            outputs = native.generate(m, state, idx, 823)
        assert outputs[0].pair != (0, 8) and outputs[1].pair == (0, 8)
        assert (
            prepare.call_count == partition.call_count == copy.call_count == 2
            and reveal.call_count == 8
        )
        assert all(torch.equal(x, y) for x, y in zip(archive, saved, strict=True))
        assert all(call.kwargs["read_only"] for call in prepare.call_args_list)
        y = dev._tensor(m, x[512:516])
        for i, pred in enumerate(outputs):
            forced = list(pred.pair) if i else None
            prepared, meta = linked._read(m, state, 823, "protected" if i else "learned", forced)
            assert meta["pages"] == list(pred.pair)
            diagnostics = {} if i == 0 else {"force": torch.tensor([[forced]])}
            first, generated, pages, _ = m.predict(state, seed=823, diagnostics=diagnostics)
            assert tuple(pages[0].tolist()) == pred.pair
            assert torch.equal(first, pred.first) and torch.equal(generated[0], pred.generated)
            assert all(
                call.args[4] is pred.prepared[2]
                for call in reveal.call_args_list[i * 4 : i * 4 + 4]
            )
            for target in (y, y[:3]):
                assert native.metrics(m, pred, target) == linked._score(
                    m, prepared, 823, target, None
                )
            # Verify that exact K/V reads correspond to recency and the actual
            # selected pair. This independently checks the native bank order.
            read = torch.tensor([[[31, *pred.pair]]])
            bank = pred.prepared[2]
            assert torch.equal(bank[1], state.keys.token_read(read))
            assert torch.equal(bank[2], state.values.token_read(read))
            assert pred.pair == tuple(partition.call_args_list[i].args[2][0, 0].tolist())
            assert pred.pair == tuple(copy.call_args_list[i].args[1][0, 0].tolist())
            damaged = (bank[0] + 1, *bank[1:])
            with pytest.raises(ValueError):
                native._check_bank(state, idx, pred.pair, damaged)


@torch.inference_mode()
def test_clean_commits_future_labels_and_roles_never_enter_the_generator():
    m, x = inputs()
    annotations = [
        dict(answer=[512, 516], evidence=[0, 128]),
        dict(answer=[768, 771], evidence=[128, 256]),
    ]
    with patch.object(m, "commit", wraps=m.commit) as writes:
        observed = panel.score_document(m, x, annotations, "related", 71)
    assert len(writes.call_args_list) == 2
    assert [a.args[0][0].tolist() for a in writes.call_args_list] == [
        x[:512].tolist(),
        x[512:768].tolist(),
    ]
    expected = linked.score_document(m, x, annotations, "related", 71)
    assert [q["lexical"]["score"] for q in observed] == [q["learned"] for q in expected]
    assert observed[0]["protected"]["rank"] == {"anchor": 1, "reply": 2}
    alternate = x.copy()
    alternate[512:] = (alternate[512:] + 1) % 96
    changed = panel.score_document(
        m, alternate, [dict(answer=[512, 516], evidence=[256, 384])], "math", 71
    )[0]
    for method in panel.MODES:
        assert changed[method]["pair"] == observed[0][method]["pair"]
    assert observed[0]["same_prediction"] == changed["same_prediction"]


@torch.inference_mode()
def test_fixed_single_key_controls_and_no_second_preparation_for_equal_pairs():
    m, x = inputs()
    with patch.object(routing, "select", wraps=routing.select) as count:
        result = panel.single(m, x, 0, 3, n=1024)
    observed = result["scores"]
    assert count.call_count == sum(
        1 + (v["lexical"]["pair"] != v["protected"]["pair"]) for v in observed.values()
    )
    assert any(v["lexical"] is v["protected"] for v in observed.values())
    ref = dev.retrieval_row(m, x, 1024, 0, 3)
    assert result["identity"]["source"] == ref["source"]
    assert observed["original"]["lexical"]["score"]["first_nll"] == pytest.approx(ref["nll"])
    assert observed["original"]["lexical"]["score"]["exact"] == ref["exact"]
    for name in ("removed", "latest", "unrelated"):
        assert observed[name]["lexical"]["score"]["exact"] == ref[name]
    assert observed["latest"]["lexical"]["score"]["stale"] == ref["stale"]
    assert observed["removed"]["support"] == {}
