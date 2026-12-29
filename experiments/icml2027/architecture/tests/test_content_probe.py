"""Fixture integrity and exact controls for the synthetic-only content reader."""

from unittest.mock import patch

import pytest
import torch

from architecture import corruption
from architecture.copy_read import CopyRead
from architecture.tests import content_probe as p
from architecture.tests.test_model import assert_dense_gradients


@pytest.mark.parametrize("offsets", [p.SEEN, p.UNSEEN])
def test_all_queried_sources_move_and_key_switch_has_a_unique_reply(offsets):
    observed = set()
    for case in ("ordinary", "shared_vocab", "near"):
        ids, active, pair, alternate = p.fixture(90872, offsets, case)
        pages = ids.view(len(ids), -1, 16)
        two = pages[torch.arange(len(ids))[:, None], pair]
        assert active[:, -32:-28].all() and active.sum() == 16 * len(ids)
        assert (pair[:, 0] != pair[:, 1]).all() and (pair < 26).all()
        for i in range(len(ids)):
            primary = ids[i, -40:-28]
            alt = alternate[i]
            if case == "near":
                assert (alt[:8] != primary[:8]).sum() == 1
                assert not (alt[8:, None] == primary[None, 8:]).any()
            for j, binding in enumerate((primary, alt)):
                assert binding[:8].unique().numel() == 8 and binding[8:].unique().numel() == 4
                starts = [t for t in range(5) if torch.equal(two[i, j, t : t + 12], binding)]
                assert len(starts) == 1 and starts[0] in offsets
                observed.update(starts)
    assert observed == set(offsets)


def test_direct_source_convolution_and_shared_relative_offsets():
    torch.manual_seed(318)
    net = p.model("content")
    head = net.copy_head
    assert head.kernel.numel() == 8192
    torch.nn.init.normal_(head.kernel)
    visible = torch.arange(16).view(1, 1, -1)
    key = visible[..., 8:]
    scores = []
    for shift in range(5):
        ids = torch.full((1, 1, 32), 50)
        ids[:, :, shift : shift + 8] = key
        ids[:, :, 15] = 1
        inp = CopyRead(ids, None, torch.ones_like(ids, dtype=torch.bool))
        output = head.condition(visible, inp).keys[0, 0]
        expected = torch.zeros_like(output)
        for page in (0, 16):
            for t in range(16):
                for address in range(t + 1):
                    token = int(ids[0, 0, page + address])
                    if token < 16:
                        expected[:, page + t] += head.kernel[:, token, 15 - (t - address)]
        torch.testing.assert_close(output, expected)
        assert output[:, 16:].eq(0).all()
        # The synthetic key has identical matching slots regardless of its
        # absolute location. Exclude position 15 with its separate test token.
        scores.append(output[:, shift + 8 : shift + 11])
        reverse = inp._replace(ids=ids.roll(16, -1))
        flipped = head.condition(visible, reverse).keys
        torch.testing.assert_close(flipped[0, 0], output.roll(16, -1))
    for item in scores[1:]:
        torch.testing.assert_close(item, scores[0])


def test_same_parameters_and_answer_training_with_fresh_nonzero_kernel_gradients():
    ids, answers, _, _ = p.fixture(997, p.SEEN, batch=2)
    rows = (ids, *corruption(ids, answers, 22))
    checks = []
    for arm in ("original", "random_rank", "content"):
        torch.manual_seed(81)
        net = p.model(arm)
        checks.append(
            [
                sum(w.numel() for w in net.parameters() if w.requires_grad),
                sum(w.numel() for w in net.parameters()),
            ]
        )
        cost, route, _, _ = net(*rows, ck=False, policy=(0, 128, 0))
        assert not route.any()
        (cost.sum() / answers.sum()).backward()
        assert_dense_gradients(net)
        if arm == "content":
            grad = net.copy_head.kernel.grad
            assert grad[:4].abs().sum() > 0 and not grad[4:].any()
    assert checks[0] == checks[1] == checks[2]


@torch.no_grad()
def test_no_current_or_future_features_and_identical_partial_predictions():
    torch.manual_seed(165)
    m = p.model("content").eval()
    torch.nn.init.normal_(m.copy_head.kernel)
    ids, _, _, _ = p.fixture(54, p.UNSEEN, batch=2)
    b = 7
    x = ids.view(2, -1, 32)
    diag = {}

    def prepare(z):
        return m.prepare(z, m.rotation(z), False, False, diagnostics=diag)

    baseline = prepare(x)
    altered = x.clone()
    altered[:, b:] = (altered[:, b:] + 41) % 96
    modified = prepare(altered)
    for j in (0, 1, 2):
        torch.testing.assert_close(
            baseline[1][5][j][:, : b + 1], modified[1][5][j][:, : b + 1], atol=0, rtol=0
        )
    prefix = ids[:, : 32 * b]
    state = m.commit(prefix)
    mask = 8
    noisy = x.clone()
    noisy[:, :, mask:] = m.cfg.mask_id
    h = m.denoise(noisy, x.new_full(x.shape[:2], 3), m.rotation(x), *baseline[:2])[0]
    expected = m.score_slots(h, baseline[1], (slice(None), b, mask))
    with patch.object(m.copy_head, "condition", wraps=m.copy_head.condition) as calls:
        predicted, _, selected, _, new = m.predict(state, prefix=x[:, b, :mask], return_state=True)
    assert calls.call_count == 1 and new.copy_ids.size(1) == state.copy_ids.size(1) + 2
    assert torch.equal(selected, baseline[2][:, b])
    torch.testing.assert_close(predicted, expected, atol=2e-5, rtol=1e-4)


def test_saved_controls_include_unseen_and_both_counterfactuals():
    import json
    from pathlib import Path

    where = Path(__file__).resolve().parent / "evidence"
    for name in ("original_740", "random_rank_740", "content_740", "content_741"):
        results = json.loads((where / (name + ".json")).read_text())
        assert results["parameters"] == 52961 and results["trainable"] == 51937
        assert set(results["train_offsets"]).isdisjoint(results["novel_offsets"])
        assert set(results["evaluation"]) == {"ordinary", "unseen", "near", "shared_vocab"}
        assert results["positions"] == 1638400 and results["rows"] == 128
        for record in results["evaluation"].values():
            conditions = record["conditions"]
            selected = record["selected"]
            assert selected["hit_first"] + selected["hit_second"] <= 1
            assert selected["exact_first"] + selected["exact_second"] <= conditions["live"]["exact"]
            assert conditions["no_copy"]["exact"] == 0
            for order in ("ab", "ba"):
                paired = selected[f"both_keys_at_{order}"]
                assert paired <= min(conditions[f"{order}_{key}"]["exact"] for key in ("a", "b"))
                assert selected["both_keys_both_orders"] <= paired
