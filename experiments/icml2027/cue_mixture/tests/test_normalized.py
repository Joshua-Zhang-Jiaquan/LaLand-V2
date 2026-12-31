from types import SimpleNamespace

import pytest
import torch

from architecture.copy_read import Terms
from cue_mixture import heads, normalized
from cycle_four import model
from evaluation import linked


def test_duplicate_group_and_post_mixture_softmax():
    torch.manual_seed(42)
    valid = torch.tensor([False, True, True, True] + [False] * 28)
    ids = torch.tensor([0, 0, 3, 3] + [0] * 28)
    read = SimpleNamespace(ids=ids[None, None], valid=valid[None, None])
    p = torch.tensor([0, 0.35, 0.25, 0.4] + [0.0] * 28)[None]
    distribution = Terms(p.log(), torch.tensor([0.2]).log(), torch.tensor([0.8]).log())
    raw = torch.randn((1, 100)).log_softmax(-1)
    # Permit an offset to expose a post-mixture correction where exp alone is wrong.
    a = Terms(
        distribution.pointer, distribution.log_keep + 0.02, distribution.log_copy + 0.02
    )
    token, lp = normalized.choose(raw, read, a)
    winner, old = heads.choose(raw, read, a)
    target = 0.2 * raw.exp()
    target[0, 0] += 0.8 * 0.35
    target[0, 3] += 0.8 * 0.65
    assert token.item() == winner.item() == target.argmax().item()
    assert lp.exp().item() == pytest.approx(target.max().item(), abs=1e-6)
    assert (old.exp() - lp.exp()).abs().item() > 1e-3


@pytest.mark.parametrize("arm", ["F1", "F2"])
@torch.inference_mode()
def test_normalized_reports_reference_confidence(arm):
    torch.manual_seed(123)
    m = model.make(arm, "tiny").eval()
    x = torch.randint(m.cfg.text_vocab, (1, 128))
    past = m.commit(x)
    packed, _ = linked._read(m, past, 42, "forced", [1, 3])
    y = x.new_full((1, 1, 32), m.cfg.mask_id)
    h, _, _ = m.denoise(y, y.new_ones((1, 1)), *packed)
    _, a, _ = heads.channels(m, h, packed[2][5], y)
    raw = m.logits(h[:, 0, 0]).float().log_softmax(-1)
    t = heads.at(a, 0)
    ref = linked.slot_logits(m, h, packed[2], (slice(None), 0, 0))
    observed = normalized.dense(raw, packed[2][5], t)
    torch.testing.assert_close(observed, ref, rtol=0, atol=1e-6)
    token, lp = normalized.choose(raw, packed[2][5], t)
    assert token.item() == ref.argmax().item()
    assert lp.exp().item() == pytest.approx(
        ref.float().softmax(-1).max().item(), abs=1e-6
    )
