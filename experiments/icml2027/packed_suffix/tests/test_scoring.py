import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from architecture import build_model, preset
from evaluation import development as native
from packed_suffix import scorer


def setup_case(b=2, n=192, **opts):
    torch.manual_seed(77)
    cfg = preset("tiny", **dict(dict(supervision="none", retrieval="lexical", copy_dim=64), **opts))
    m = build_model(cfg).eval()
    x = torch.randint(0, cfg.text_vocab, (b, n))
    # Repeated source IDs and a valid zero in the bank.
    x[:, ::11] = 0
    x[:, 64:76] = x[:, 16:28]
    return m, x


@pytest.mark.parametrize("width", [1, 2, 5, 8, 16, 31])
@pytest.mark.parametrize("hierarchy", [True, False])
def test_equal_aggregates(width, hierarchy):
    m, x = setup_case(hierarchy=hierarchy)
    orig = native.score_suffix(m, x, 64, head_off=True)
    with patch.object(m, "denoise", wraps=m.denoise) as op:
        out = scorer.score_suffix(m, x, 64, head_off=True, width=width)
    assert op.call_count == 1 + math.ceil(31 / width)
    for a, b in zip(out, orig, strict=True):
        assert a == pytest.approx(b, abs=2e-6, rel=0)
    assert all(p.grad is None for p in m.parameters())


@pytest.mark.parametrize(
    "changes",
    [
        dict(retrieval="none", copy_dim=0),
        dict(retrieval="exhaustive", memory="write"),
        dict(retrieval="indexed", memory="forget"),
        dict(retrieval="recent", memory="gated"),
        dict(refinement="deterministic", rounds=2, hierarchy=False),
        dict(refinement="diffusion", rounds=2, location="persistent", teacher_dim=32),
    ],
)
@pytest.mark.parametrize("amp", [False, True])
def test_per_target_oracle(changes, amp):
    m, x = setup_case(b=2, n=224, **changes)
    with (
        torch.no_grad(),
        torch.autocast("cpu", enabled=amp, dtype=torch.bfloat16, cache_enabled=False),
    ):
        out, _ = scorer.losses(m, x, 96, width=7)
        y, rot, plan, bank = scorer.prefix(m, x, 96)
        masked, ce, correct = out[True]
        for k in range(32):
            observed = y.clone()
            observed[:, :, k:] = m.cfg.mask_id
            h = m.denoise(observed, y.new_full(y.shape[:2], 4 - k // 8), rot, plan, bank)[0]
            scores = native.slot_logits(m, h, bank, k)
            labels = y[:, :, k]
            loss = F.cross_entropy(
                scores.flatten(0, 1), labels.flatten(), reduction="none"
            ).view_as(labels)
            torch.testing.assert_close(ce[:, :, k], loss, rtol=0, atol=2e-6)
            assert torch.equal(correct[:, :, k], scores.argmax(-1) == labels)
            if k == 0:
                torch.testing.assert_close(masked[:, :, 0], loss, rtol=0, atol=2e-6)


@pytest.mark.parametrize("k", [0, 1, 7, 8, 15, 16, 23, 24, 31, 32, 59])
def test_prefix_only(k):
    m, x = setup_case(b=1, hierarchy=False, refinement="deterministic", rounds=2)
    alt = x.clone()
    alt[:, x.shape[1] - 64 + k :] = (alt[:, x.shape[1] - 64 + k :] + 1) % m.cfg.text_vocab

    def logits(seq):
        with torch.no_grad():
            y, rot, plan, bank = scorer.prefix(m, seq, 64)
            _, h, _ = scorer.features(m, y, rot, plan, bank, 8)
            return native.slot_logits(m, h, bank, k % 32)[:, k // 32]

    torch.testing.assert_close(logits(x), logits(alt), rtol=0, atol=0)


def test_rejections():
    m, x = setup_case()
    for width in [0, False, -1, 1.5, 32]:
        with pytest.raises(ValueError):
            scorer.score_suffix(m, x, 32, width=width)
    for seq in [x.float(), x[:, 1:], x.new_full(x.shape, m.cfg.mask_id)]:
        with pytest.raises(ValueError):
            scorer.score_suffix(m, seq, 32)
    with pytest.raises(ValueError):
        scorer.score_suffix(m.train(), x, 32)
    with pytest.raises(ValueError):
        scorer.score_suffix(setup_case(decoder="ar")[0], x, 32)
