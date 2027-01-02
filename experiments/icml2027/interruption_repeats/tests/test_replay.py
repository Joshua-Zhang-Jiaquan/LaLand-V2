"""Identity checks on generated histories and the released parent only."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from interrupted.index import Index
from interrupted.observe import LEVELS, episode
from interruption_repeats import header, parent, report
from interruption_repeats.run import capture, run


class Replay(TestCase):
    def test_closed_parent(self):
        result = parent()
        self.assertFalse(result["comparison"]["decisions"]["advance"])
        self.assertEqual(result["source"], header()["earlier"])
        with self.assertRaises(ValueError):
            parent(dict(result, new=[]))

    def test_invalid_parent_stops(self):
        with patch("interruption_repeats.run.bind", return_value=lambda: {}), \
                patch("interruption_repeats.run.spans.classify") as spy:
            with self.assertRaisesRegex(ValueError, "earlier replay"):
                run()
            spy.assert_not_called()

    def test_tap(self):
        local = np.arange(21000, 25096, dtype="<u4")
        opened = tuple(np.full(12288, j, dtype="<u4") for j in range(24))
        opened[0][-512:] = local[-512:]
        opened[20][-400:] = local[-506:-106]
        opened[-1][-256:] = local[-262:-6]
        native = np.full(256, np.log(248070.))
        args = (opened, tuple(map(Index, opened)), local, native, native)
        actual, gain = capture(*args)
        expected = episode(*args)
        self.assertEqual(set(actual), set(expected))
        for k in expected:
            np.testing.assert_array_equal(actual[k], expected[k])
        self.assertEqual(gain.shape, (7, 256))
        levels = dict(zip(LEVELS, actual["means"], strict=True))
        for name, row in zip(report.PATHS, gain, strict=True):
            self.assertAlmostEqual(row.mean(), levels[name]-levels["posterior"], places=12)
