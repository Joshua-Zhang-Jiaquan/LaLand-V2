"""Generated inputs exercise both observer paths without a reader or stored data."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from archive_calibration import measure as packed_rules
from archive_calibration import run as packed_prior
from backoff_state import EMPTY
from calibrated_cache import measure as ordinary_rules
from calibrated_cache import run as ordinary_prior
from remote_abstain import CUT, START
from vote_state import run


class ReachedParent(Exception):
    pass


# These globals are intentionally replaced by confirmation_training.binding.bind.
observer = ordinary_rules.observer
one = packed_rules.one
capture = packed_prior.capture


def ordinary_fixture():
    words = np.random.default_rng(15).integers(0, 128, size=16384, dtype=np.uint32)
    mean = np.full(256, np.log(128.))
    original_rows = []
    calls = observer(original_rows)
    calls(words, words[::-1].copy(), mean)
    if len(original_rows) != 1:
        raise ValueError("wrong original row count")
    return "generated"


def packed_fixture(*unused, **kwargs):
    prefix = np.zeros(START, dtype=np.uint32)
    prefix[:15] = np.arange(15)
    prefix[-4:] = prefix[10:14]
    prefix[CUT // 2 + 14] = 99
    donor = prefix[:CUT].copy()
    y = (14,) + tuple(range(401, 656))
    rows = [((14, 14, 4),)] + [()] * 255
    groups = [EMPTY] * 256
    views = [(rows, groups), ([()] * 256, groups), (rows, groups)]
    native = np.full(256, 4.0)
    record = (y, native, None, (prefix[:CUT], donor))
    adaptive = packed_rules.analysis.episode(native, y, rows, groups, CUT)[0][0]
    with patch.object(packed_rules, "_lists", return_value=views):
        one(prefix, donor, record, native, adaptive)
    return "generated"


def short_run():
    return capture()


class Hooks(TestCase):
    def trial(self, name, function):
        # The private-run parent must reject a partial sample before summarizing.
        def stop(actual, replay):
            self.assertEqual(name, actual)
            self.assertEqual(replay, "generated")
            raise ReachedParent

        with patch.object(run, "parent", new=stop), patch.object(
                run, "summary", wraps=run.summary) as tracker:
            with self.assertRaises(ReachedParent):
                function()
            self.assertEqual(tracker.call_count, 1)
            current, swapped, neural, local = tracker.call_args.args
            for arm in (current, swapped):
                self.assertEqual(256, len(arm["losses"]["safe"]))
                self.assertLess(arm["checks"]["loss_error"], 2.e-10)
            self.assertEqual(len(neural), len(local))

    def test_ordinary_hook(self):
        with patch.object(ordinary_prior, "collect", new=ordinary_fixture):
            self.trial("calibrated_cache", run.ordinary)
        self.assertIs(ordinary_prior.observer, observer)

    def test_packed_hook(self):
        with patch.object(packed_prior, "capture", new=packed_fixture), patch.object(
                packed_prior, "run", new=short_run):
            self.trial("archive_calibration", run.packed)
        self.assertIs(packed_prior.capture, capture)
