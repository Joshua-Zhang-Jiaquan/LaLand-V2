"""Standalone CE output and gradient checks including restored and recomputed chunks."""

from types import SimpleNamespace

import torch

from laland.hl_objective import cache_start, chunk_ce


def test_cache(device="cpu"):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x = torch.randn((4, 65, 32), device=device, requires_grad=True)
    w = torch.randn((503, 32), device=device, requires_grad=True)
    ids = torch.randint(503, (4, 65), device=device)
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[2, 23:] = False
    valid[0, 4:9] = False
    valid[3, 1:] = False
    valid[:, 0] = False
    rows = int(valid.sum())
    assert rows == 145
    chunk = 32
    per = 4 * w.shape[0]
    assert cache_start(rows, chunk, len(w), -1) == rows
    assert cache_start(rows, chunk, len(w), 16 * per) == rows
    assert cache_start(rows, chunk, len(w), 17 * per) == 128
    assert cache_start(rows, chunk, len(w), 49 * per) == 96
    assert cache_start(rows, chunk, len(w), rows * per) == 0
    ref = None
    for limit, expected in [
        (0, 0),
        (1, 0),
        (17 * per, 17),
        (49 * per, 49),
        (rows * per, rows),
        (2**30, rows),
    ]:
        counter = SimpleNamespace(cached_ce_rows=0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            y = chunk_ce(x, w, ids, valid, chunk, live_limit=limit, counter=counter)
        if device == "cpu" or limit in (0, 2**30):
            assert counter.cached_ce_rows == expected, (counter.cached_ce_rows, expected)
        got = (y.detach(), *torch.autograd.grad(y.sum(), (x, w)))
        if ref is None:
            ref = got
        for a, b in zip(ref, got):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    zero = chunk_ce(x, w, ids, torch.zeros_like(valid), chunk, live_limit=2**30)
    assert not zero.any() and not torch.autograd.grad(zero.sum(), x)[0].any()
    print(device, "masked loss and gradients agree across CE cache settings", flush=True)


if __name__ == "__main__":
    test_cache()
    if torch.cuda.is_available():
        test_cache("cuda")
