import hashlib

import numpy as np
import pytest

from copy_state import __main__ as run
from distant_sums import custody


def test_packed_stats_recover_and_detect_tampering(tmp_path):
    a = np.ones((3, 8, 32), dtype=np.float64)
    a[1, :, 4] = -np.inf
    row = run.pack(0, a, 0.0001)
    b, _ = run.unpack(0, row)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        run.unpack(1, row)
    with pytest.raises(ValueError):
        run.unpack(0, dict(row, error=0.02))
    meta = dict(split="training")
    custody.emit(tmp_path / run.FILES[0], meta)
    custody.emit(tmp_path / run.FILES[1], row)
    digest = hashlib.sha256()
    for name in run.FILES[:2]:
        custody.consume(digest, tmp_path / name)
    rows, chain = run.saved(tmp_path, digest.hexdigest(), False, meta)
    assert len(rows) == 1 and chain.hexdigest() == digest.hexdigest()
    with pytest.raises(ValueError):
        run.saved(tmp_path, digest.hexdigest(), True, meta)
    with pytest.raises(ValueError):
        run.saved(tmp_path, None, False, meta)
    (tmp_path / run.FILES[1]).rename(tmp_path / run.FILES[2])
    with pytest.raises(ValueError):
        run.saved(tmp_path, digest.hexdigest(), False, meta)


def test_order_and_training_checkpoints():
    assert len(run.FILES) == 513 and len(run.CASES) == 512
    for i in range(128):
        assert run.CASES[256 + i] == (1, i, 16384)
        assert run.CASES[384 + i] == (1, i, 4096)
