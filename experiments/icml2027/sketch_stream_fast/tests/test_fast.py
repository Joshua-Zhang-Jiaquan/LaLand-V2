"""Generated records only. Compare retained and timed paths with the frozen reader."""

import os
import unittest

import numpy as np

from confirmation_training.binding import bind
from sketch_clock import rows
from sketch_compose import compose
from sketch_law import Batch, predict
import sketch_stream as original
from sketch_stream.tests import test_stream as cases
import sketch_stream_fast as fast
from sketch_stream_fast.tests.fixtures import wide


def _same_run(test, measured, ref):
    test.assertEqual(measured.work, ref.work)
    for field in ("pred", "hit", "clipped", "nll"):
        a, b = getattr(measured, field), getattr(ref, field)
        test.assertEqual(a.dtype, b.dtype)
        test.assertEqual(a.tobytes(), b.tobytes())


def _same_law(test, measured, ref):
    for a, b, names in (
        (measured, ref, ("pred", "listed", "residual", "adjustment", "scale", "delta", "logz")),
        (measured._batch, ref._batch, ("ptr", "words", "logp", "X", "_other", "_other_lp",
                                       "_top", "_high", "_scale", "_adjustment", "_rest")),
    ):
        for key in names:
            x, y = getattr(a, key), getattr(b, key)
            test.assertEqual(x.dtype, y.dtype)
            test.assertEqual(x.shape, y.shape)
            test.assertEqual(x.tobytes(), y.tobytes(), key)
            if a is measured:
                test.assertFalse(x.flags.writeable)


def _check_full(test, args):
    marks = []
    result = fast.replay(*args, mark=marks.append)
    audit = original.verify(result, *args)
    test.assertIs(fast.verify, original.verify)
    test.assertLessEqual(max(audit["max_abs_law"], audit["max_abs_nll"]), 1e-12)
    test.assertEqual(audit["targets"], 256)
    test.assertEqual(result.work["index_bytes"], 7333976)
    expected = original.replay(*args)
    _same_run(test, result, expected)
    phases = original.PHASES
    test.assertEqual(marks, list(phases[:2]) + [phases[2]] * 15 + list(phases[3:5])
                     + list(phases[5:-1]) * 256 + ["release"])
    for left, right in zip(result.steps, expected.steps, strict=True):
        test.assertEqual((left.key, left.second, left.composition),
                         (right.key, right.second, right.composition))
        for name in original.PATHS:
            _same_law(test, left.forecasts[name], right.forecasts[name])
        _same_law(test, left.searches["LS"].law, right.searches["LS"].law)
    del expected
    lean = fast.replay(*args, retain=False)
    test.assertEqual(lean.steps, ())
    _same_run(test, lean, result)
    return result


class Compact(unittest.TestCase):
    def setUp(self):
        self.args = self.fixture[:-1]
        self.lp = self.fixture[-1]
        self.scored = self.result

    @classmethod
    def setUpClass(cls):
        if len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("run with a single numerical CPU thread")
        fast.warm()
        cls.fixture = cases.generated()
        cls.result = _check_full(cls(), cls.fixture[:-1])

    @classmethod
    def tearDownClass(cls):
        del cls.fixture, cls.result

    def test_clipping_and_bindings(self):
        self.assertGreater(self.scored.work["clipped_entries"], 0)
        self.assertGreater(self.scored.work["changed_codes"], 0)
        self.assertIs(original.Reader.forecast.__globals__["rows"], rows)
        self.assertIs(original.replay.__globals__["Reader"], original.Reader)
        self.assertIs(fast.replay.__globals__["Reader"], fast.Reader)
        self.assertIs(fast.replay.__code__, original.replay.__code__)
        self.assertIs(fast.Reader.forecast.__code__, original.Reader.forecast.__code__)

    # Exercise unchanged upstream future-access traps (including state and
    # token releases), dense ID checks, chronology and failures on this reader.
    test_guarded_replay = bind(cases.TestStream.test_guarded_replay_and_edited_future,
                               replay=fast.replay)
    test_dense_scores = bind(cases.TestStream.test_direct_native_columns, Reader=fast.Reader)
    test_sequence = bind(cases.TestStream.test_incremental_writer_and_observation,
                         Reader=fast.Reader)
    test_invalid_inputs = bind(cases.TestStream.test_reject_wrong_inputs,
                               Reader=fast.Reader, replay=fast.replay)


class Broad(unittest.TestCase):
    def test_wider_support(self):
        args = wide()
        result = _check_full(self, args)
        self.assertGreater(result.work["max_width"], 55)
        self.assertGreater(result.work["entries"], 8000)
        x, bits, trace, transform, weights = args
        fp32 = (bits.astype(np.uint32) << 16).view(np.float32)
        _same_run(self, fast.replay(x, fp32, trace, transform, weights, retain=False), result)


def _parts(ids, lp, other, residual, theta=0.):
    args = (np.array([0, len(ids)], np.int32), np.array(ids, np.int32),
            np.array(lp, np.float64), np.ones((len(ids), 40), np.float32))
    rank = dict(top=np.array([ids[0]], np.int32), high=np.array([lp[0]], np.float64),
                residual_top=np.array([other], np.int32), residual_high=np.array([residual]))
    coef = np.zeros(40)
    coef[0] = theta
    return (fast._predict(fast._One(*args, **rank), coef),
            predict(Batch(*args, **rank), coef))


class Boundaries(unittest.TestCase):
    def test_max_union_clipping_and_ties(self):
        leader = list(range(1, 16))
        def tie(others, weight):
            words = leader + list(others)
            return _parts(words, [-8.] * len(words), 0, -8., weight)
        gl, ll, lr = tie(range(16, 48), 35.), tie(range(48, 80), -35.), tie(range(48, 144), 35.)
        actual, work = fast._compose(gl[0], ll[0], lr[0])
        reference, expected = compose(gl[1], ll[1], lr[1])
        _same_law(self, actual, reference)
        self.assertEqual(work, expected)
        self.assertEqual(work["max_listed"], 143)
        self.assertGreater(work["clipped_entries"], 0)
        for other, expected_winner in ((0, 0), (16, 1)):
            actual, reference = _parts(leader, [-8.] * 15, other, -8.)
            _same_law(self, actual, reference)
            self.assertEqual(actual.pred[0], expected_winner)
        bad = tie((155,), 0.)[0]
        with self.assertRaises(ValueError):
            fast._compose(gl[0], bad, lr[0])

    def test_rounding_repair_zero_tail_and_rounded_target(self):
        words = list(range(1, 16))
        p = np.full(15, 1. / 15 + 1.e-9)
        x, ref = _parts(words, np.log(p), 0, -24., -70.)
        _same_law(self, x, ref)
        self.assertGreater(x.adjustment[0], 0.)
        self.assertEqual(x.residual[0], 0.)
        self.assertEqual(x.pred[0], 1)
        with self.assertRaises(ValueError):
            x.observe(np.array([0], np.int32), np.array([-24.]))
        lp = -8.123456789
        x, ref = _parts(words, [-5.] + [-7.] * 13 + [float(np.float32(lp))], 0, -7.)
        for token, value in ((15, lp), (0, -7.), (54, -10.)):
            target = np.array([token], np.int32), np.array([value])
            self.assertEqual(x.observe(*target).nll[0], ref.observe(*target).nll[0])
        for token, value in ((15, -10.), (0, -8.), (54, -6.), (1, -10.), (15, np.nan)):
            with self.assertRaises(ValueError):
                x.observe(np.array([token], np.int32), np.array([value]))


if __name__ == "__main__":
    unittest.main()
