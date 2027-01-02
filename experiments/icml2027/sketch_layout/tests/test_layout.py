"""Generated 16K example where a preceding address changes batch alignment."""
from hashlib import sha256
import unittest

import numpy as np

from confirmation_training.binding import bind
from sketch_clock.tests.generated import fixture
from sketch_index import VOCAB
import sketch_intervention as si
import sketch_law as law
from sketch_layout import _equivalent, _gap, measure, predict
from sketch_trial.addresses import lookup
from sketch_trial.features import propose


def nearby():
    rng = np.random.default_rng(5)
    n, length, v = 256, 16384, 128
    words = rng.integers(0, v, length, dtype=np.uint32)
    words[:v] = np.arange(v)
    words[-1] = 0
    codes = rng.integers(2**64, size=length, dtype=np.uint64)
    scores = -4.7 - .005 * np.arange(v)
    top = np.tile(np.arange(16, dtype=np.uint32), (n, 1))
    trace = dict(
        words=words[:v], first=np.arange(v), nknown=np.full(n, v),
        dictionary=np.tile(scores.astype(np.float32), (n, 1)), pred=top[:, 0],
        high=np.full(n, scores[0]), entropy=np.full(n, 6.),
        top_id=top, top_lp=scores[top], target=scores[words[-n:]], y=words[-n:],
        fingerprint=sha256(words.astype("<u4").tobytes()).hexdigest(),
    )
    freq = np.zeros(VOCAB)
    freq[:v] = rng.uniform(size=v)
    original = codes[-n:]
    changed = original.copy()
    changed[-2] ^= np.uint64(256)
    keys = dict(F=original, R=changed, P=si.placebo(original, changed))
    locations = {}

    def record(*args):
        raw = lookup(*args)
        locations[name] = raw.positions
        return raw

    observed = bind(propose, lookup=record)
    proposals = {}
    for name, key in keys.items():
        proposals[name] = observed(words, codes, trace, freq, "F") if name == "F" else (
            observed(words, codes, trace, freq, "R", key))
    return words, trace, keys, locations, proposals


class Order(unittest.TestCase):
    def test_one_bit_on_penultimate_row(self):
        words, trace, keys, locations, proposals = nearby()
        self.assertEqual([len(proposals[k].batch.words) for k in "FR"], [11527, 11530])
        outputs, observed = {}, {}
        for head, seed in zip("FR", (8, 11), strict=True):
            theta = np.random.default_rng(seed).normal(size=40)
            for path, q in proposals.items():
                f = predict(q.batch, theta)
                other = law.predict(q.batch, theta)
                self.assertTrue(np.array_equal(f.pred, other.pred))
                _gap(f.delta, other.delta)
                _gap(f.logz, other.logz)
                outputs[path + head] = q, f
                observed[path + head] = q.observe(f, words, trace)[0]
        (_, _, stat), counts = _equivalent(keys, locations, outputs)
        self.assertEqual(stat["key_changes"], 1)
        self.assertGreaterEqual(counts, 3 * 255)
        for second in ("R", "P"):
            same = np.all(locations["F"] == locations[second], axis=1)
            self.assertTrue(same[-1])
            for head in "FR":
                a, b = observed["F" + head], observed[second + head]
                for field in ("pred", "hit", "nll"):
                    self.assertEqual(getattr(a, field)[same].tobytes(),
                                     getattr(b, field)[same].tobytes())
        # A real feature change must fail even if rounded probabilities happen to agree.
        proposals["R"].batch.X[-1, 0] += np.float32(.125)
        with self.assertRaisesRegex(ValueError, "different X"):
            _equivalent(keys, locations, outputs)

    def test_forward_and_cross(self):
        checks, primary, _, secondary, proof = measure(*fixture()[:-1])
        self.assertEqual(checks["mutations"], 7)
        self.assertEqual(proof["targets"], 2560)
        self.assertLessEqual(max(proof["maximum"].values()), 1e-12)
        for k in "LSFR":
            reference = primary[k][0]
            name = k if k in "LS" else k + k
            self.assertEqual(reference.nll.tobytes(), secondary[0][name].tobytes())
            self.assertEqual(reference.hit.tobytes(), secondary[1][name].tobytes())

    def test_large_distance_rejected(self):
        for value in (1.001e-12, np.nan, np.inf):
            with self.assertRaises(ValueError):
                _gap(np.zeros(1), np.array([value]))
