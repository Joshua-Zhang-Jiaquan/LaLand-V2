"""Tiny independent high-level and dense comparisons. No model or file inputs."""

from math import log
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from adaptive_greedy import Heads, Session
from dual_greedy import Emission


class Toy:
    """Context-dependent neural emissions with repeated pointer IDs and invalid slots."""

    def __init__(self, vocab=13):
        self.vocab = vocab
        self.seen = []
        self.calls = 0

    @property
    def position(self):
        return len(self.seen)

    def prefill(self, ids):
        self.seen.extend(ids)

    def append(self, y):
        self.seen.append(y)

    def emit(self):
        self.calls += 1
        x = (np.sin(np.arange(self.vocab) + sum(self.seen[-4:])) * 1.5).astype(np.float32)
        ids = ((self.position+1) % self.vocab, self.seen[-1], self.seen[-1], -1)
        return Emission(x, ids, (True, True, True, False),
                        (log(.33), log(.28), log(.39), 1234.), log(.79), log(.21))


class Flat(Toy):
    def emit(self):
        return Emission(np.zeros(self.vocab), (), (), (), 0., -np.inf)


def scan(ids, width, left=0):
    """Enumerate suffix matches directly, independent of both indexes."""
    matches = []
    for p in range(len(ids)-1, left+width-1, -1):
        if ids[p-width:p] == ids[-width:]:
            matches.append(p)
            if len(matches) == 4:
                break
    if width < 4 or not matches:
        return matches
    for k in range(5, 17):
        longer = [p for p in matches if p-k >= left and ids[p-k:p] == ids[-k:]]
        if not longer:
            break
        matches = longer
    return matches


def freq(ids, pp, v):
    return np.bincount([ids[p] for p in pp], minlength=v) / len(pp)


class Dense:
    """Entire vocabulary, probability-space weights, brute-force prefix scans."""

    def __init__(self):
        self.post = np.ones(2)
        self.tracker = np.ones(2)
        self.short = np.array([3., 1., 1., 1.])
        self.credit = {}

    def run(self, history, left, e, y):
        v = len(e.logits)
        native = np.exp(e.logits.astype(float))
        native *= np.exp(e.log_keep) / native.sum()
        for i, valid in enumerate(e.valid):
            if valid:
                native[e.ids[i]] += np.exp(e.log_copy + e.pointer[i])
        local = scan(history, 4, left)
        q = (native + freq(history, local, v))/2 if local else native
        post = np.average([native, q], weights=self.post, axis=0)
        pp = scan(history, 4)
        mass = {p: (1/len(pp)+29*self.credit.get(p-1, 0.))/32 for p in pp}
        inner = post * (1-sum(mass.values()))
        for p in pp:
            inner[history[p]] += mass[p]
        keyed = np.average([post, inner], weights=self.tracker, axis=0)
        experts = [keyed]
        active = False
        for j in (1, 2, 3):
            recent = [] if pp else scan(history, j)
            active |= bool(recent)
            experts.append((31*keyed + freq(history, recent, v))/32 if recent else keyed)
        adaptive = np.average(experts, weights=self.short, axis=0)
        # Only now reveal the choice to all three filters.
        self.credit = {p: mass[p]/inner[y] for p in pp if history[p] == y}
        self.post *= [native[y], q[y]]
        self.tracker *= [post[y], inner[y]]
        self.short *= [p[y] for p in experts]
        for weights in (self.post, self.tracker, self.short):
            weights /= weights.sum()
        return np.array([native, post, keyed, adaptive]), (bool(pp), active)


class Check(unittest.TestCase):
    def test_every_id_every_step(self):
        rng = np.random.default_rng(55)
        sequence = rng.integers(0, 8, 96).tolist()
        prefix = sequence + [9]*28 + sequence[:4]
        forced = sequence[4:] + [11]*18 + rng.integers(0, 5, 95).tolist()
        for left in (0, 96):
            reader, oracle, history = Toy(), Dense(), prefix.copy()
            with Session(reader, prefix, neural_start=96, posterior_start=left) as run:
                flags = set()
                for i, y in enumerate(forced):
                    self.assertEqual(reader.seen, history[96:])
                    ids = run.predict()
                    self.assertEqual(run.predict(), ids)
                    self.assertEqual(reader.calls, i+1)
                    e = Toy()
                    e.prefill(history[96:])
                    probs, gates = oracle.run(history, left, e.emit(), y)
                    nll = np.array([run.scores(t) for t in range(reader.vocab)]).T
                    np.testing.assert_allclose(-nll, np.log(probs), rtol=0, atol=3e-13)
                    self.assertEqual(ids, tuple(probs.argmax(axis=1)))
                    step = run.accept(y)
                    self.assertEqual((step.position, step.id, step.greedy), (len(history), y, ids))
                    self.assertEqual(step.nll, tuple(nll[:, y]))
                    self.assertEqual((step.exact, step.short), gates)
                    self.assertLessEqual(step.candidates, 45)
                    flags.add(gates)
                    if left and not i:
                        # A full hit suppresses short keys even when its source was cropped.
                        self.assertEqual(step.nll.native, step.nll.posterior)
                        self.assertNotEqual(step.nll.posterior, step.nll.keyed)
                    history.append(y)
                self.assertEqual(flags, {(False, False), (True, False), (False, True)})
                self.assertEqual(run.work["emissions"], len(forced))
                self.assertEqual(run.work["accepted"], len(forced))
                self.assertEqual(run.work["neural_prefill"], 32)

    def test_feedback_mutation_and_lazy_consumption(self):
        prefix = np.tile(np.arange(8, dtype="<u4"), 8)
        for rule in Heads._fields:
            original = prefix.copy()
            reader = Toy()
            with Session(reader, original, targets=64) as run:
                original[:] = 0
                decisions = list(run.generate(64, rule))
                chosen = [getattr(x.greedy, rule) for x in decisions]
                self.assertEqual(reader.seen[64:], chosen)
                self.assertEqual(run.remaining, 0)
                with self.assertRaises(ValueError):
                    run.predict()
            with Session(Toy(), prefix) as replay:
                def future():
                    for i, token in enumerate(chosen):
                        self.assertEqual(replay.position, 64+i)
                        yield token
                self.assertEqual(decisions, list(replay.teacher_forced(future())))
            with Session(Toy(), prefix) as altered:
                replay = list(altered.teacher_forced(chosen[:20]+[12]*44))
                self.assertEqual(replay[:20], decisions[:20])
                self.assertEqual(replay[20].greedy, decisions[20].greedy)
        with Session(Toy(), prefix, targets=1) as run:
            step = run.step()
            self.assertEqual(step.greedy.adaptive, step.id)

    def test_ties_and_far_tail(self):
        prompt = list(range(32))
        with Session(Flat(40), prompt) as run:
            step = run.step(2)
            self.assertEqual(step.greedy, (0, 0, 0, 0))
            self.assertEqual(step.candidates, 1)
            step = run.step()
            self.assertEqual(step.greedy, (0, 0, 0, 3))
            self.assertEqual(step.id, 3)
        with Session(Flat(), [1, 2, 3, 4, 8, 1, 2, 3, 4, 5]+[0]*18+[1, 2, 3, 4]) as run:
            self.assertEqual(run.predict(), (0, 5, 5, 5))

        class Tail(Toy):
            def emit(self):
                return Emission(np.array([0., -1e4, -2e4]), (), (), (), 0., -np.inf)

        with Session(Tail(3), [1]*32) as run:
            for item in run.teacher_forced([1]*32+[2, 1]*112):
                self.assertTrue(all(np.isfinite(item.nll)))
                self.assertLessEqual(max(run.excess), log(2)+2e-10)
            self.assertEqual(run.work["accepted"], 256)

    def test_reject_invalid(self):
        for x in ([0]*31, [0]*31+[True], [0]*31+[13], np.zeros(32), np.zeros((32, 1))):
            with self.assertRaises(ValueError):
                Session(Toy(), x)
        for kw in (dict(neural_start=-1), dict(posterior_start=True), dict(targets=0),
                   dict(targets=257), dict(targets=True)):
            with self.assertRaises(ValueError):
                Session(Toy(), [0]*32, **kw)
        with Session(Toy(), [0]*32) as s:
            with self.assertRaises(ValueError):
                s.accept(3)
            with self.assertRaises(ValueError):
                list(s.generate(1, "new-head"))
            with self.assertRaises(ValueError):
                list(s.teacher_forced([None]))
            greedy = s.predict()
            for y in (13, -1, True, 1., np.bool_(True)):
                with self.assertRaises(ValueError):
                    s.accept(y)
            self.assertEqual(s.predict(), greedy)
            self.assertEqual(s.remaining, 256)
        with self.assertRaises(ValueError):
            s.predict()

    def test_ordinary_policy(self):
        from ordinary_backoff.score import policy

        rng = np.random.default_rng(12)
        ids = rng.integers(0, 13, 16384, dtype="<u4")
        ids[-128:] = ids[400:528]
        for width in (4096, 16384):
            prefix = ids[-width:-256]
            with Session(Toy(), prefix, neural_start=width-4096) as run:
                steps = list(run.teacher_forced(ids[-256:]))
                self.assertEqual(run.work["short_queries"], 3*sum(not s.exact for s in steps))
                self.assertEqual(run.work["candidates"], sum(s.candidates for s in steps))
            losses = np.array([s.nll for s in steps]).T
            old, _, _ = policy(ids[-width:], losses[0])
            np.testing.assert_allclose(losses, old[[0, 1, 2, 4]], rtol=0., atol=2e-12)

    def test_anchored_posterior_matches_original_stream(self):
        from copy_path import Reader

        ids = np.random.default_rng(78).integers(0, 13, 8192).tolist()
        ids[-256:-128] = ids[23:151]
        ids[-128:] = ids[-384:-256]
        ref = Reader(ids[:-256])
        with Session(Toy(), ids[:-256], neural_start=4096, posterior_start=4096) as run:
            for step in run.teacher_forced(ids[-256:]):
                ref.predict()
                base = ref.observe(step.id, step.nll.native)
                self.assertAlmostEqual(step.nll.keyed, base, delta=1e-11)
                self.assertEqual(ref.index.position, run.position)

    def test_compact_indexes(self):
        import short_index
        import suffix_packed

        ids = np.random.default_rng(3).integers(0, 7, 512, dtype="<u4")
        ids[-64:] = ids[:64]
        with Session(Toy(), ids[:256], posterior_start=128) as ref:
            expected = list(ref.teacher_forced(ids[256:]))
        with TemporaryDirectory() as tmp, short_index.built(collisions=True) as short:
            packed = suffix_packed.Library(suffix_packed.binding(tmp, collisions=True))
            with Session(Toy(), ids[:256], posterior_start=128, library=short,
                         exact_library=packed) as trial:
                self.assertEqual(expected, list(trial.teacher_forced(ids[256:])))
                self.assertEqual(trial.work, ref.work)
