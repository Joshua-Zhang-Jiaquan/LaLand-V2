"""Keep single-piece groups exactly once, with explicit backing storage costs."""

import pytest
import torch

from architecture import build_model, preset
from packed_prefill import prefill
from packed_prefill.layout import estimate
from packed_prefill.observe import archive_size, fingerprint


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("n", [4096, 4128, 8256])
@torch.no_grad()
def test_backing_and_branch(bf16, n):
    cfg = preset("tiny", retrieval="lexical", supervision="none", copy_dim=64)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(14243)
        model = build_model(cfg).eval()
        original = torch.randint(cfg.text_vocab, (1, n))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        base = model.commit(original)
        digest = fingerprint(base)
        future = model.commit(original[:, :32], base)
        expected_answer = model.predict(base, generate=False)
        for policy in ("copy", "compact", "native"):
            x = original.clone()
            actual, counts = prefill(model, x, single=policy)
            x.zero_()
            assert fingerprint(actual) == digest
            assert counts == estimate(n, 1, cfg.kv_heads, cfg.dh, 2 if bf16 else 4, single=policy)
            if policy == "native":
                assert archive_size(actual) == archive_size(base) > counts["archive_bytes"]
            else:
                assert archive_size(actual) == counts["archive_bytes"]
            assert fingerprint(model.commit(original[:, :32], actual)) == fingerprint(future)
            branch = model.commit(original[:, 32:64], actual)
            assert fingerprint(branch) != fingerprint(future)
            for a, b in zip(model.predict(actual, generate=False), expected_answer, strict=True):
                if b is None:
                    assert a is None
                else:
                    assert torch.equal(a, b)
            assert fingerprint(actual) == digest
            assert fingerprint(base) == digest


def test_policy_checks():
    with pytest.raises(ValueError):
        estimate(4096, 1, 2, 8, 2, single=True)
    for n in (4096, 4128, 8224, 16384):
        rows = [estimate(n, 1, 2, 8, 2, single=policy) for policy in ("copy", "compact", "native")]
        savings = [row["net_copy_bytes_saved"] for row in rows]
        assert savings == sorted(savings)
        if n <= 4128:
            assert rows[-1]["packed_archive_copy_bytes"] == 0
        if n == 16384:
            assert len(set(savings)) == 1
