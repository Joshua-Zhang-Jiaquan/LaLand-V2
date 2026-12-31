"""Tiny generated observer and cold request, varying both independent axes."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from aligned_time.session import _Aligned
from confirmation_training.binding import bind
from fixed_attention import Session
from prepared_incremental import Native, _Session
from prepared_incremental.tests.test_prepared import generated, tiny, ids
from reader_cost import stamp
from aligned_span import run, timeline
from aligned_span.stats import intervals

SHORT = {"A": (256, 1), "B": (256, 2), "C": (512, 1), "D": (512, 2)}


def resized(net, x, key, incremental=False):
    return tiny(Session if incremental else Native, net, x, key, SHORT[key][0])


class EndToEnd(TestCase):
    def test_required_identity(self):
        self.assertEqual(torch.get_num_threads(), 1)
        net = generated()
        repeat = ids(512)
        clean = np.random.default_rng(16).integers(0, 96, 576).tolist()
        with patch.object(_Aligned, "__init__", bind(_Session.__init__, _start=resized)), patch.object(
            run, "Native", resized
        ), patch.object(run, "CONFIG", SHORT):
            for x, y, flag in ((repeat, repeat[48:112], True), (clean[:512], clean[512:], False)):
                for key, (width, n) in SHORT.items():
                    with self.subTest(key=key, repeat=flag):
                        both = run.compare(net, key, x, y, flag)
                        a, b = both["native"], both["prepared"]
                        self.assertEqual(a["commits"], b["commits"])
                        self.assertEqual(len(set(b["commits"])), 2)
                        self.assertEqual(a["timeline"], timeline(width, len(x)))
                        self.assertEqual(a["forward"]["table_casts"], 64)
                        self.assertEqual(b["setup"]["table_casts"], 1)
                        self.assertEqual(b["forward"]["weight_cast_values"], 0)
                        self.assertEqual(b["result"]["observed"]["decode_queries"], 2 * n)
                        self.assertEqual(set(a["projections"].values()), {2048})
                        self.assertEqual(set(b["projections"].values()), {64})
                        self.assertEqual(b["scratch"], [b["result"]["work"]["block_kv_peak_bytes"]] * 2)
                        if flag:
                            timed = run.timed(net, key, x, y, stamp())
                            self.assertEqual(timed["result"], b["result"])
                            self.assertEqual(
                                intervals(timed["stamps"]), {t: timed[t] for t in ("cpu", "wall")}
                            )
        self.assertFalse(any(m._forward_hooks for m in net.modules()))
