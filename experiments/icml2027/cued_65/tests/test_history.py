import torch

from cued_65 import check


def test_decisions_ignore_future_edits():
    x = torch.arange(check.CROP, dtype=torch.long)
    # Make one remote cue with a successor and one two-token-only overlap.
    cut = check.CROP - 256
    x[cut - 16 : cut] = x[160:176]
    x[cut + 30 : cut + 32] = x[320:322]
    f, a, p = check.resolve(x)
    assert f[0, 2] and not f[0, 0]
    assert f[1, 0] and not f[1, 2]
    assert not f[2:].any()
    changed = x.clone()
    changed[cut + 32 :] = 0
    g, b, q = check.resolve(changed)
    assert (f[:2] == g[:2]).all() and torch.equal(p[:, :2], q[:, :2])
    assert (a[1, :2] == b[1, :2]).all()
    assert len(check.source()) == 64
