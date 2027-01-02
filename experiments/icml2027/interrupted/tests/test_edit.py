"""Generated prefix edits on live short and long gates."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from calibrated_cache import State
from calibrated_cache.reference import products
from interrupted.index import Index
from interrupted.mix import Trust
from interrupted.observe import episode
from ordinary_backoff.score import lists


def run(ids, raw, bank, native):
    # Independent local likelihood products plus exact replay of historical
    # floating point in order to check the strict recent-only equality.
    rows, small = lists(ids)
    actual = []
    s = State()
    for i, (row, short) in enumerate(zip(rows, small, strict=True)):
        p = s.predict(row, short, 3840+i)
        loss, s = p.observe(int(ids[3840+i]), float(native[i]))
        actual.append(loss)
    ref = products(ids[-256:].tolist(), native.tolist(), rows, small)
    np.testing.assert_allclose(actual, [r[0] for r in ref], rtol=0., atol=1.e-12)
    laws = []
    original = Trust.predict

    def record(t, inputs):
        p = original(t, inputs)
        laws.append(p)
        return p

    with patch.object(Trust, "predict", record):
        result = episode(raw, bank, ids, native, np.array(actual))
    assert len(laws) == 7*256
    return laws, result


class TestEdit(TestCase):
    def test_full_forecast_prefix(self):
        rng = np.random.Generator(np.random.PCG64(715))
        ids = rng.integers(0, 79, 4096, dtype="<u4")
        pages = tuple(rng.integers(0, 79, 12288, dtype="<u4") for _ in range(24))
        pages[0][-200:] = ids[3790:3990]
        pages[17][-120:] = ids[3890:4010]
        bank = tuple(map(Index, pages))
        native = np.log(79.) + rng.random(256)
        forecasts, evidence = run(ids, pages, bank, native)
        self.assertTrue(all(n > 0 for n in evidence["work"]))
        pivot = 93
        changed = ids.copy()
        changed[3840+pivot:] += 900
        nll = native.copy()
        nll[pivot:] += 2.
        altered, _ = run(changed, pages, bank, nll)
        # All six upper laws and the symmetrically reordered check are
        # identical through the edited token. Evidence may change afterward.
        edge = 7*(pivot+1)
        self.assertEqual(forecasts[:edge], altered[:edge])
        self.assertNotEqual(forecasts[edge], altered[edge])
