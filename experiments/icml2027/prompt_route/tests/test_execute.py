"""Generated prompt routing integration and the development stop rule."""

from hashlib import sha256
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from interrupted.index import Index
from interrupted.observe import episode as earlier
from prompt_route import eligible, header, wire
from prompt_route.observe import aggregate, episode
from prompt_route.report import LEVELS
from prompt_route.run import run
from prompt_route.verify import cost


def data():
    ids = np.arange(25000, 29096, dtype="<u4")
    key = np.arange(12288, dtype="<u4")
    key[-4096:] = ids
    distractors = tuple(np.full(12288, i, dtype="<u4") for i in range(23))
    native = np.full(256, log(248070.))
    return ids, (key, *distractors), native


class Joined(TestCase):
    def test_precondition(self):
        # A failing decision must stop before any call to the replay.
        failed = dict(comparison=dict(decisions=dict(advance=False)))
        with TemporaryDirectory() as folder:
            p = Path(folder)/"result.json"
            b = wire(failed)
            p.write_bytes(b)
            expected = sha256(b).hexdigest()
            with self.assertRaisesRegex(ValueError, "wrong parent"):
                eligible(p, "0"*64)
            with patch("prompt_route.verify_prior", return_value=failed), \
                    patch("prompt_route.run.parent.panel") as spy:
                with self.assertRaisesRegex(ValueError, "did not qualify"):
                    run(p, expected)
                spy.assert_not_called()
            with self.assertRaises(ValueError):
                eligible(p, expected)
            self.assertEqual(header(expected)["parent"], expected)

    def test_correct_choice(self):
        ids, opened, native = data()
        parent = earlier(opened, tuple(map(Index, opened)), ids, native, native)
        new = episode(opened, ids, native, native, parent)
        s = dict(zip(LEVELS, new["means"], strict=True))
        self.assertEqual(new["choices"], (0, 0, None, None))
        self.assertEqual(s["flat"], s["prompt"])
        self.assertEqual(s["selected"], s["alone"])
        for name in ("wrong", "exchange", "removed", "recent"):
            self.assertAlmostEqual(s[name], s["native"], places=12)
        self.assertLess(s["prompt"], s["posterior"])
        self.assertLess(s["prompt"], s["fixed"])
        self.assertLess(s["prompt"], s["rotate"])
        want = -np.logaddexp(-s["alone"]*256, -s["recent"]*256)+log(2.)
        self.assertAlmostEqual(256*s["prompt"], want, places=10)
        c = dict(effects={k: dict(mean=v-s["prompt"]) for k, v in s.items()})
        e = aggregate([new]*240)
        cost(e, c)
        self.assertEqual(e["distinct_mask_probes"], 3840*240)
        self.assertEqual(e["earlier_lookups"], 61440)
        for change in (dict(earlier_lookups=0), dict(envelope_error=1.e-8),
                       dict(maximum_selected_bytes=49152), dict(maximum_excess=.7)):
            with self.assertRaises(ValueError):
                cost(dict(e, **change), c)

    def test_abstention_and_no_fallback_by_order(self):
        ids, pages, native = data()
        pages = tuple(pages[1:]) + (pages[-1],)
        old = dict(means=np.full(10, native.mean()))
        new = episode(pages, ids, native, native, old)
        self.assertEqual(new["choices"], (None,)*4)
        self.assertTrue(np.all(new["means"] == native.mean()))
        e = aggregate([new]*240)
        self.assertEqual(e["earlier_lookups"], 0)
        self.assertEqual(e["total_selected_bytes"], 0)
        cost(e, dict(effects={k: dict(mean=0.) for k in LEVELS}))
