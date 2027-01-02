"""A known-answer episode with an oracle specialist and 22 silent distractors."""
from math import log
from unittest import TestCase

import numpy as np

from backoff_state import EMPTY
from calibrated_cache.reference import products
from interrupted import header, wire
from interrupted.index import Index
from interrupted.observe import WIDTH, episode, packet
from interrupted.report import LEVELS
from interrupted.verify import _checks, _overlap
from short_report_262 import near


def data():
    local = np.arange(10000, 14096, dtype="<u4")
    original = np.arange(WIDTH, dtype="<u4")
    original[-4096:] = local
    quiet = [np.arange(WIDTH, dtype="<u4")+30000+i for i in range(23)]
    native = np.full(256, log(248070.))
    return local, (original, *quiet), native


class TestEpisode(TestCase):
    def test_registration(self):
        h = header()
        self.assertEqual(h["min_lag"], h["total"]-255-h["opening"])
        self.assertEqual(h["interruption"], 22*WIDTH)
        self.assertEqual(h["neural"], 4096)
        self.assertEqual(h["split"], "development")
        self.assertEqual(h["total"], 23*WIDTH+4096)
        self.assertEqual(wire(h), wire(header()))

    def test_oracle(self):
        local, opened, native = data()
        bank = tuple(map(Index, opened))
        r = episode(opened, bank, local, native, native)
        s = dict(zip(LEVELS, r["means"], strict=True))
        for k in ("recent", "removed", "exchange"):
            self.assertAlmostEqual(s[k], s["native"], places=12)
        self.assertEqual(s["global"], s["alone"])
        self.assertLess(s["posterior"], s["pooled"])
        self.assertLess(s["posterior"], s["rotate"])
        self.assertLess(s["posterior"], s["fixed"])
        self.assertEqual(r["top"], 255)
        self.assertEqual(r["work"].tolist(), [256, 256, 0])
        self.assertEqual(r["peak_atoms"], 1)
        self.assertLessEqual(r["checks"].max(), 2.e-9)
        self.assertGreater(r["aligned"], 254.)
        # Recompute aligned losses with 64-digit probability products.
        answers = local[-256:].tolist()
        rows = [((WIDTH-256+j, y, 16),) for j, y in enumerate(answers)]
        exact = products(answers, native.tolist(), rows, [EMPTY]*256)
        oracle = sum(p[0] for p in exact)
        self.assertAlmostEqual(s["alone"]*256, oracle, places=10)
        total = -np.logaddexp(-oracle-log(46.), -native.sum()+log(45./46))
        self.assertAlmostEqual(s["posterior"]*256, total, places=9)
        self.assertTrue(near(r["address_excess"], log(46.)))

    def test_wrong_recent(self):
        local, opened, native = data()
        with self.assertRaisesRegex(ValueError, "recent"):
            episode(opened, tuple(map(Index, opened)), local, native, native-1.)

    def test_prefix_only(self):
        local, opened, _ = data()
        bank = tuple(map(Index, opened))
        for i in (0, 1, 100, 255):
            cursor = 3840+i
            copy = local.copy()
            copy[cursor:] += 30
            a, _ = packet(opened, bank, local[cursor-16:cursor], ((), EMPTY))
            b, _ = packet(opened, bank, copy[cursor-16:cursor], ((), EMPTY))
            self.assertEqual(a, b)
            self.assertEqual(a[1][0], ((WIDTH-256+i, int(local[cursor]), 16),))
            self.assertNotEqual(a[25][0], a[1][0])
            self.assertEqual(a[1], a[-1])
            self.assertEqual(a[24], a[0])

    def test_bad_overlap(self):
        o = dict(histories=240, pairs=120, duplicate_histories=0, duplicate_openings=0,
                 duplicate_mate_pairs=0, duplicate_recipient_donor_pairs=0,
                 duplicate_within_donor_pairs=0)
        for k in ("donor", "own", "mate"):
            o[k+"_overlap_pairs"] = 5
            o[k+"_overlap_histories"] = 8
        _overlap(o, dict(flagged=5))
        for bad in (dict(duplicate_mate_pairs=1), dict(donor_overlap_pairs=6),
                    dict(mate_overlap_histories=11), dict(duplicate_histories=1)):
            with self.assertRaises(ValueError):
                _overlap(dict(o, **bad), dict(flagged=5))

    def test_bad_account(self):
        lo = 23*(49152+48)
        e = dict(active=0, pages=23*61440, exact_postings=0, short_postings=0, atoms=0,
                 peak_atoms=0, maximum_index_bytes=lo, total_index_bytes=240*lo,
                 mean_aligned=1/46., mean_recent=.5, strict_top=0, gain_first64=0.,
                 gain_remaining=0., prefix_error=0., step_error=0., envelope_error=0.,
                 excess_recent=0., excess_alone=0.)
        fake = dict(effects=dict(recent=dict(mean=0.), alone=dict(mean=0.)))
        _checks(e, fake)
        for bad in (dict(prefix_error=1.e-6), dict(mean_aligned=1.), dict(active=1),
                    dict(gain_first64=.1), dict(excess_recent=.7), dict(atoms=1),
                    dict(strict_top=61440), dict(total_index_bytes=lo)):
            with self.assertRaises(ValueError):
                _checks(dict(e, **bad), fake)
