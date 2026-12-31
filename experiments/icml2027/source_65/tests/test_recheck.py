import numpy as np
import pytest

from source_65 import recheck, analysis


def test_cross_implementation_block_means_and_cluster_intervals():
    rng = np.random.default_rng(1729)
    # Distinct copies in each slot. Preserve single precision at capture.
    x = rng.random((2, 55, 2, 8, 2, 8, 32), dtype=np.float32)
    labels = [
        d
        for d, n in zip(recheck.DOMAINS, recheck.COUNTS, strict=True)
        for _ in range(2 * n)
    ]
    records = x.reshape(2, 110, 8, 2, 256).astype(np.float64)
    occurrences = [[("absent", "absent")] * 8 for _ in labels]
    rates = analysis.panel(
        dict(zip(recheck.READERS, records, strict=True)), labels, occurrences
    )
    result = recheck.verify(x, rates["readers"])
    assert result["intervals"] == 216 and result["max_abs"] < 1e-12
    rates["readers"]["F2"]["live"]["all"]["gain_4"]["ci95"][0] += 1e-7
    with pytest.raises(ValueError, match="resampling"):
        recheck.verify(x, rates["readers"])


def test_reciprocal_draws_preserve_domain_totals():
    idx = recheck.draws()
    assert idx.shape == (10000, 55)
    start = 0
    for n in recheck.COUNTS:
        block = idx[:, start : start + n]
        assert block.min() >= start and block.max() < start + n
        start += n
