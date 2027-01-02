"""Standard-library checks. No process group, device, data or model is needed."""

import ast
from collections import Counter
from contextlib import contextmanager
from inspect import getsource
from textwrap import dedent
from types import SimpleNamespace as Box
import unittest

import clock_updates as trial
from clock_updates import counts, smoke
from reuse_session import Session
from reuse_updates import smoke as previous


def fixture(tiny, limit=None):
    world = 2 if tiny else 8
    peers = [(rank, []) for rank in range(world)]
    steps = [(0, False), (1, False), (1, False), (0, True), (1, True), (1, True)]
    for shift, cached in steps if limit is None else [(n, True) for n in range(limit)]:
        linked = ([shift % 4] if tiny else
                  [(shift + 2 * i) % 8 + (i // 2) * 8 for i in range(4)])
        for rank, group in peers:
            prior = Counter(backward=11, empty=5, empty_replay=5)
            seen, visits = prior.copy(), []
            for idx in (rank, rank + world):
                if idx in linked:
                    active, empty, labels = (1, 3, 16) if tiny else (1, 31, 64)
                else:
                    active, empty, labels = (4, 0, 256) if tiny else (512, 0, 131072)
                seen.update(backward=active, empty=empty, empty_replay=empty)
                if cached:
                    size = 8 if tiny else 64
                    visits.append((
                        Box(forward=active + empty, replay=active + empty, backward=1,
                            casts=1, projections=labels * 2),
                        Box(forward=size, replay=size, gaussians=size, clock_builds=2,
                            seed_builds=1),
                    ))
            group.append(counts.observe(shift, cached, seen, prior, visits))
    return peers


class Coverage(unittest.TestCase):
    def test_full_rotation(self):
        for kind, length in (("cpu", None), ("cpu", 2), ("cpu", 120),
                             ("cuda", None), ("cuda", 120)):
            peers = fixture(kind == "cpu", length)
            counts.verify(kind, length, peers)
            if kind == "cuda":
                for step in range(len(peers[0][1])):
                    records = [rows[step] for _, rows in peers]
                    self.assertEqual(sorted(v["backward"] for v in records), [513] * 4 + [1024] * 4)
                    self.assertEqual(sum(v["empty"] for v in records), 124)

    def test_reject_missing_and_changed(self):
        peers = fixture(False)
        bad = peers[6][1][-1]
        for key in tuple(bad):
            for value in (float(bad[key]), bad[key] + 1):
                saved, bad[key] = bad[key], value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    counts.verify("cuda", None, peers)
                bad[key] = saved
        for changed in (peers[:7], peers[::-1], peers + peers[:1]):
            with self.assertRaises(ValueError):
                counts.verify("cuda", None, changed)
        for length in (0, 1, 2, True, 119, 121):
            with self.assertRaises(ValueError):
                counts.verify("cuda", length, peers)
        peers[0][1].pop()
        with self.assertRaises(ValueError):
            counts.verify("cuda", None, peers)
        with self.assertRaises(ValueError):
            counts.observe(0, True, Counter(), Counter(), [])

    def test_admission(self):
        device = Box(type="cuda")
        valid = dict(passed=True, exact=True)
        pairs = {name: valid.copy() for name in (
            "nr_vs_n2", "c1_vs_n1", "c2_vs_n2", "cr_vs_n2", "cr_vs_c2")}
        proof = dict(valid, comparisons=pairs)
        for item in (None, valid, dict(proof, passed=1), dict(proof, exact=False),
                     dict(proof, comparisons=dict(pairs, extra=valid))):
            with self.assertRaises(ValueError):
                trial.run(device, None, arithmetic=item)
        with self.assertRaises(ValueError):
            trial._run(device, None, arithmetic=proof, _limit=2)
        pairs["cr_vs_n2"]["exact"] = False
        with self.assertRaises(ValueError):
            trial.run(device, None, arithmetic=proof)
        for limit, arithmetic in ((1, None), (2, proof), (120, {})):
            with self.assertRaises(ValueError):
                trial._run(Box(type="cpu"), None, arithmetic=arithmetic, _limit=limit)


class Bindings(unittest.TestCase):
    def test_only_capture_binding_added(self):
        def body(fn):
            return ast.parse(dedent(getsource(fn))).body[0]

        inherited = body(Session._call)
        candidate = body(trial._Session._candidate)
        candidate.name = inherited.name
        self.assertEqual(candidate.args.args.pop().arg, "visits")
        call, = (node.value for node in candidate.body if isinstance(node, ast.Assign)
                 and ast.unparse(node.targets[0]) == "run")
        extra = call.keywords.pop()
        self.assertIsNone(extra.arg)
        self.assertEqual(ast.unparse(extra.value), "_with_clock(fn, self._audit, visits)")
        self.assertEqual(ast.dump(candidate), ast.dump(inherited))

    def test_lease_on_success_and_error(self):
        trace, visits = [], []
        ddp = Box(module=Box(_lease=None))

        class Native:
            @contextmanager
            def row(self, ddp, *args):
                self.args = args
                trace.append("native")
                ddp.module._lease = Box(counts="head")
                try:
                    yield
                finally:
                    trace.append("close")
                    ddp.module._lease = None

        @contextmanager
        def reuse(net):
            self.assertIsNotNone(net._lease)
            trace.append("reuse")
            try:
                yield "counts"
            finally:
                trace.append("release")

        observer = trial._capture(Native, reuse, visits)()
        for fail in (False, True):
            trace.clear()
            try:
                with observer.row(ddp, 3, 5):
                    if fail:
                        raise ArithmeticError
            except ArithmeticError:
                self.assertTrue(fail)
            self.assertEqual(trace, ["native", "reuse", "release", "close"])
            self.assertEqual(observer.args, (3, 5))
            self.assertIsNone(ddp.module._lease)
            self.assertEqual(visits, [("head", "counts")])

    def test_combined_control_and_cached_candidate(self):
        # Insert a local fake behind the adapter in the MRO. No framework imports.
        trace = []

        class Fake(Session):
            def __init__(self, machine, *, enhanced, audit):
                self._audit = audit
                self._completed = self._offset = 0
                trace.append((enhanced, audit))

            def _call(self, fn, machine, args, kwargs):
                trace.append("original")
                machine.ddp.module.witness.update(backward=8)
                return ("ok",)

        class Probe(trial._Session, Fake):
            def _candidate(self, fn, machine, args, kwargs, visits):
                trace.append("clock")
                machine.ddp.module.witness.update(backward=8)
                for _ in range(2):
                    visits.append((Box(forward=4, replay=4, projections=512, casts=1, backward=1),
                                   Box(forward=8, replay=8, gaussians=8,
                                       clock_builds=2, seed_builds=1)))
                return ("ok",)

        machine = Box(ddp=Box(module=Box(witness=Counter(), refiner=Box(cells=[Box()]))))
        observed = []
        for clocked, audit in ((False, True), (True, True), (True, False)):
            session = Probe(machine, enhanced=clocked, audit=audit, observed=observed)
            self.assertEqual(session._call(None, machine, (), {}), ("ok",))
            self.assertEqual(observed[-1], counts._expected("cpu", 1, 0, clocked))
        self.assertEqual(trace, [(True, True), "original", (True, True), "clock",
                                 (True, False), "clock"])

    def test_memory_limit_and_method_escape(self):
        instance = trial._Session.__new__(trial._Session)
        instance._audit = instance.clocked = True
        instance.observed = []
        marker = (None, None, object())
        instance._candidate = lambda *args: marker
        net = Box(witness=Counter(), refiner=Box(cells=[Box()]))
        machine = Box(ddp=Box(module=net))
        self.assertIs(instance._call(None, machine, (), {}), marker)
        self.assertEqual(instance.observed, [])
        net.refiner.forward = object()
        instance._candidate = lambda *args: (object(), {}, None)
        with self.assertRaises(ValueError):
            instance._call(None, machine, (), {})

    def test_smoke_uses_private_arms(self):
        for flag in (False, True):
            command = smoke._start(flag)
            compile(command, "gloo", "exec")
            self.assertIn("from clock_updates.smoke import ", command)
        self.assertIs(smoke._timed.__globals__["_rank"], smoke._rank)
        self.assertIsNot(smoke._rank.__globals__, previous._rank.__globals__)
        for key in ("witnessed", "_run"):
            self.assertIs(smoke._rank.__globals__[key], getattr(trial, key))
            self.assertIsNot(smoke._rank.__globals__[key], previous._rank.__globals__[key])
