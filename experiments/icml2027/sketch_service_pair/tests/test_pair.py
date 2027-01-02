"""Generated GR route checks with simulated clocks, cursors and engines only."""

from contextlib import contextmanager
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from confirmation_training.binding import bind
from sketch_native import Adapter
import sketch_service as service
import sketch_service_pair as pair
import sketch_stream
import sketch_stream_fast as fast
from sketch_trial.projection import Transform


class _Heads(dict):
    pass


class _Capture:
    def __init__(self, cursor):
        self._cursor = cursor
        self.sim = cursor._owner
        self.sim.tick("capture")

    def prefill(self, prefix):
        assert np.array_equal(prefix, self.sim.words[12288:16128])
        self.sim.tick("neural prompt")
        self._cursor.position = 3840
        return 3840

    def emit(self):
        self.sim.tick("emission")
        i = self._cursor.position - 3840
        return i, i

    def accept(self, token):
        assert token == self._cursor.position - 3840 + 70
        self.sim.tick("accept")
        self._cursor.position += 1


class _Adapter(Adapter):
    def project(self, emission):
        self.sim.tick("project")
        def observe(law, token):
            assert token == 70 + emission == law.pred[0]
            self.sim.tick("observe")
            return 1.25, SimpleNamespace(pred=law.pred, nll=(.75,))
        return SimpleNamespace(pred=emission, native=emission, observe=observe)


class _Engine:
    nbytes = 7333976

    def __init__(self, transform, weights):
        self.sim = weights.sim
        assert transform is self.sim.transform and weights is self.sim.weights
        self.sim.constructed.append(type(self))
        self.position = 0
        self.sim.tick("construct")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.sim.tick("release")

    def prefill(self, prompt, states):
        assert states == 3840
        assert np.array_equal(prompt, self.sim.words[:16128])
        self.sim.tick("index prompt")
        self.position = len(prompt)

    def forecast(self, state, native, *, dense):
        assert dense and state == native == self.position - 16128
        self.sim.tick("forecast", self.cost)
        return SimpleNamespace(pred=(70 + native,))

    def accept(self, token):
        assert token == self.position - 16128 + 70
        self.sim.tick("write")
        self.position += 1


class _Original(_Engine):
    cost = 4


class _Optimized(_Engine):
    cost = 1


class _Fixture:
    """Keep real public dispatch and timing bytecode. Replace every costly boundary."""

    def __init__(self):
        self.words = np.arange(16384, dtype=np.uint32)
        self.words[16128:16161] = np.arange(70, 103)
        self.words[16161:] = np.iinfo(np.uint32).max
        self.words.setflags(write=False)
        self.adapter = _Adapter()
        self.adapter.sim = self
        self.transform = Transform(np.zeros(64), np.ones(64), np.zeros(service.VOCAB))
        self.weights = _Heads({k: np.zeros(40) for k in "LSFR"})
        self.weights.sim = self
        self.control = dict(native_calibrated=[[i, 1.25, i, 1.] for i in range(33)],
                            GL=[[i, .5] for i in range(33)], GR=[[i+70, .75] for i in range(33)],
                            maximum_law_error=1e-15, emissions="a"*64, states="b"*64)
        self._replica = object()
        self._current = None
        self.elapsed = 0
        self.events, self.constructed, self.cursors = [], [], []
        self.after = lambda: None
        sketch = bind(service._sketch, Capture=_Capture, stamp=self.stamp, gc=self)
        self.route = bind(pair._route, _SKETCH=sketch)

    def tick(self, name, amount=1):
        self.elapsed += amount
        self.events.append(name)

    def stamp(self):
        self.tick("stamp", 0)
        return 100 + self.elapsed, 300 + 2*self.elapsed

    def collect(self):
        self.tick("collect", 500)

    @contextmanager
    def open(self):
        assert self._current is None
        cursor = SimpleNamespace(_owner=self, _inner=object(), position=0, vocab=service.VOCAB)
        self.cursors.append(cursor)
        self._current = cursor
        self.tick("open")
        try:
            yield cursor
        finally:
            cursor._inner = self._current = None
            self.tick("closed")
            self.after()

    def run(self, i=0, *, route=None, open_reader=None):
        fn = bind(pair.run, _route=self.route if route is None else route,
                  _READERS=dict(original=_Original, optimized=_Optimized),
                  _configuration=bind(pair._configuration, Adapter=_Adapter), _warm=lambda: ())
        return fn(i, self.words, self.open if open_reader is None else open_reader,
                  self.adapter, self.transform, self.weights, control=self.control)


class Dispatch(TestCase):
    def test_real_transitive_binding_without_invoking_either_constructor(self):
        before = dict(vars(service))
        pair._bindings()
        self.assertIs(service.Reader, sketch_stream.Reader)
        self.assertIsNot(fast.Reader, service.Reader)
        for arm, cls in (("original", service.Reader), ("optimized", fast.Reader)):
            self.assertIs(pair._READERS[arm], cls)
            witness = pair._Witness(cls, None)
            fn = pair._route(witness)
            self.assertIs(fn.__code__, service.timed.__code__)
            inner = fn.__globals__["_sketch"]
            self.assertIsNot(inner, service._sketch)
            self.assertIs(inner.__code__, service._sketch.__code__)
            self.assertIs(inner.__globals__["Reader"], cls)
            for k in ("Capture", "gc", "stamp", "ExitStack", "STEPS"):
                self.assertIs(inner.__globals__[k], vars(service)[k])
            self.assertIs(inner.__globals__["_gr_prefix"].__self__, witness)
            self.assertIs(inner.__globals__["_gr_emit"].__self__, witness)
        self.assertIs(service.timed.__globals__["_sketch"], service._sketch)
        self.assertIs(service._sketch.__globals__["Reader"], sketch_stream.Reader)
        self.assertEqual(set(before), set(vars(service)))
        for key, val in before.items():
            self.assertIs(vars(service)[key], val)
        with self.assertRaisesRegex(ValueError, "bindings"):
            bind(pair._bindings, _READERS=dict.fromkeys(pair._ARMS, service.Reader))()

    def test_inputs_and_warm_guards(self):
        f = _Fixture()
        pair._configuration(Adapter(), f.transform, f.weights)
        with self.assertRaisesRegex(ValueError, "adapter"):
            pair._configuration(f.adapter, f.transform, f.weights)
        with self.assertRaisesRegex(ValueError, "adapter"):
            pair._configuration(Adapter(64), f.transform, f.weights)
        cold = SimpleNamespace(_library=SimpleNamespace(cache_info=lambda: SimpleNamespace(currsize=0)))
        with self.assertRaisesRegex(ValueError, "warm"):
            bind(pair._warm, sketch_features=cold)()

    def test_actual_constructor_dispatch_stops_before_allocation(self):
        # The first original initializer check rejects the sentinel. Inspect
        # the real instance in that frame without patching either reader or
        # permitting any index allocation, real capture or real clock calls.
        f = _Fixture()
        for arm, cls in (("original", sketch_stream.Reader), ("optimized", fast.Reader)):
            fn = f.route(pair._Witness(pair._READERS[arm], f.adapter))
            try:
                fn(f.open, None, f.adapter, object(), f.weights, "GR",
                   f.words[:16128], f.words[16128:16161])
            except ValueError as exc:
                self.assertIn("invalid fixed transform", str(exc))
                tb = exc.__traceback__
                classes = []
                while tb is not None:
                    frame = tb.tb_frame
                    if frame.f_code in (fast.Reader.__init__.__code__,
                                       sketch_stream.Reader.__init__.__code__):
                        classes.append(type(frame.f_locals["self"]))
                    tb = tb.tb_next
                self.assertEqual(classes, [cls] * (2 if arm == "optimized" else 1))
            else:
                self.fail("expected the sentinel to stop initialization")
            self.assertIsNone(f._current)

    def test_generated_route_costs_and_closing(self):
        before = (service.Reader, service.Capture, service._sketch, service._gr_emit, service.stamp)
        for i in (0, 4):
            f = _Fixture()
            result = f.run(i)
            expected = [_Original, _Optimized] if i == 0 else [_Optimized, _Original]
            self.assertEqual(f.constructed, expected)
            self.assertIsNot(f.cursors[0], f.cursors[1])
            self.assertTrue(all(x._inner is None for x in f.cursors))
            self.assertIsNone(f._current)
            for arm, step in (("original", 9), ("optimized", 6)):
                out = result[arm]
                self.assertEqual(out["path"], "GR")
                self.assertEqual(out["witness"]["reader"], arm)
                self.assertEqual(out["witness"]["emissions"], 33)
                self.assertEqual((out["hits"], out["nll"]), (33, 24.75))
                cpu = [5 + step*n for n in (0, 1, 8, 32, 33)]
                cpu.append(cpu[-1]+2)
                self.assertEqual(out["cpu"], cpu)
                self.assertEqual(out["wall"], [2*t for t in cpu])
            one = ["collect", "stamp", "open", "capture", "construct",
                   "neural prompt", "index prompt", "stamp"]
            for n in range(1, 34):
                one.extend(("emission", "project", "forecast", "observe", "accept", "write"))
                if n in (1, 8, 32, 33):
                    one.append("stamp")
            one.extend(("release", "closed", "stamp"))
            self.assertEqual(f.events, one*2)
            chk = pair.audit(json.loads(json.dumps(result)), i, f.words, f.control)
            self.assertEqual(chk, dict(original=0., optimized=0., between=0.,
                                       law=1.e-15, byte_differences=0))
        self.assertEqual(before, (service.Reader, service.Capture, service._sketch,
                                  service._gr_emit, service.stamp))

    def test_no_witness_or_wrong_route(self):
        f = _Fixture()
        previous = f.run()["original"]
        with self.assertRaisesRegex(ValueError, "unwitnessed"):
            f.run(route=lambda witness: lambda *args: previous)

        def fallback(witness):
            fn = f.route(witness)
            return bind(fn, _sketch=bind(fn.__globals__["_sketch"], Reader=_Original))
        with self.assertRaisesRegex(ValueError, "prefill"):
            f.run(i=1, route=fallback)
        self.assertIsNone(f._current)

    def test_cost_pairs_must_use_the_same_model_and_inputs(self):
        f = _Fixture()
        def change():
            f.weights["S"][0] = 3.
        f.after = change
        with self.assertRaisesRegex(ValueError, "paired inputs"):
            f.run()
        self.assertEqual(len(f.constructed), 1)
        f = _Fixture()
        def switched():
            if f.cursors:
                f._replica = object()
            return f.open()
        with self.assertRaisesRegex(ValueError, "single prepared replica"):
            f.run(open_reader=switched)


class Receipts(TestCase):
    def setUp(self):
        self.f = _Fixture()
        self.pair = self.f.run(4)

    def audit(self, data):
        return pair.audit(data, 4, self.f.words, self.f.control)

    def test_schedule_maps_index_to_service_position(self):
        visits = [0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10, 11, 14, 15, 12, 13]
        first = (0, 1, 0, 1, 1, 0, 1, 0)*2
        for i, offset in enumerate(first):
            left = ["original", "optimized"]
            expected = left if not offset else left[::-1]
            self.assertEqual(pair.order(i), expected)
            ref = service.identity(visits[i], self.f.words)
            self.assertEqual(pair.identity(i, self.f.words), dict(ref, order=expected))
        for invalid in (-1, 16, 1., True):
            with self.assertRaises(ValueError):
                pair.order(invalid)
        # Invalid, unread suffix sentinels can change without invalidating the pair.
        changed = self.f.words.copy()
        changed[16161:] = 0
        with self.assertRaises(ValueError):
            pair.identity(4, changed)
        changed.setflags(write=False)
        pair.audit(self.pair, 4, changed, self.f.control)
        for j in (0, 12288, 16127, 16128, 16160):
            changed = self.f.words.copy()
            changed[j] += 1
            changed.setflags(write=False)
            with self.assertRaisesRegex(ValueError, "history"):
                pair.audit(self.pair, 4, changed, self.f.control)
        with self.assertRaisesRegex(ValueError, "history"):
            pair.audit(self.pair, 6, self.f.words, self.f.control)

    def test_no_missing_swapped_or_repurposed_arm(self):
        for key in ("original", "optimized", "stream", "order"):
            p = deepcopy(self.pair)
            del p[key]
            with self.assertRaises(ValueError):
                self.audit(p)
        p = deepcopy(self.pair)
        p["order"].reverse()
        with self.assertRaises(ValueError):
            self.audit(p)
        p = deepcopy(self.pair)
        p["original"], p["optimized"] = p["optimized"], p["original"]
        with self.assertRaisesRegex(ValueError, "dispatch"):
            self.audit(p)
        for arm in ("original", "optimized"):
            p = deepcopy(self.pair)
            del p[arm]["witness"]
            with self.assertRaises(ValueError):
                self.audit(p)
            p = deepcopy(self.pair)
            p[arm]["witness"]["emissions"] -= 1
            with self.assertRaisesRegex(ValueError, "dispatch"):
                self.audit(p)
            for key, value in (("path", "GL"), ("index_bytes", 0), ("hits", True),
                               ("hits", 1), ("nll", 0.), ("serial", [])):
                p = deepcopy(self.pair)
                p[arm][key] = value
                with self.assertRaises(ValueError):
                    self.audit(p)

    def test_bad_clocks_and_substitution(self):
        for arm in ("original", "optimized"):
            for clock in ("cpu", "wall"):
                for bad in ([1]*6, [0, 1, 2, 3, 4, 5], [True, 2, 3, 4, 5, 6],
                            [1., 2, 3, 4, 5, 6], [1, 2, 3, 5, 4, 6], list(range(1, 6))):
                    p = deepcopy(self.pair)
                    p[arm][clock] = bad
                    with self.assertRaisesRegex(ValueError, "clock"):
                        self.audit(p)
                p = deepcopy(self.pair)
                p[arm][clock][-1] += 1
                with self.assertRaisesRegex(ValueError, "dispatch"):
                    self.audit(p)

    def test_missing_malformed_or_changed_control(self):
        for key, value in (("emissions", "x"*64), ("maximum_law_error", 2.e-12),
                           ("GR", []), ("native_calibrated", []), ("cpu", [1]*6)):
            c = dict(self.f.control)
            c[key] = value
            with self.assertRaises(ValueError):
                pair.audit(self.pair, 4, self.f.words, c)
        with self.assertRaises(ValueError):
            pair.audit(self.pair, 4, self.f.words, self.pair["original"])
        c = dict(self.f.control, states="0"*64)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            pair.audit(self.pair, 4, self.f.words, c)
        for name, j in (("native_calibrated", 0), ("native_calibrated", 1), ("GR", 0), ("GR", 1)):
            c = deepcopy(self.f.control)
            c[name][0][j] += 1
            with self.assertRaisesRegex(ValueError, "decision|loss"):
                pair.audit(self.pair, 4, self.f.words, c)

    def test_nll_tolerance_and_pairwise_error(self):
        def change(arm, delta):
            item = self.pair[arm]
            item["serial"][0][3] = .75 + delta
            item.update(service.totals(item["serial"], self.f.words[16128:16161]))
            case = pair.identity(4, self.f.words)
            digest = pair._reference(self.f.control, self.f.words[16128:16161])
            raw = {k: item[k] for k in pair._RUN}
            item["witness"] = pair._receipt(arm, case, digest, raw)
        change("optimized", 8.e-13)
        errors = self.audit(self.pair)
        self.assertEqual(errors["byte_differences"], 1)
        self.assertGreater(errors["between"], 0)
        self.assertLess(errors["between"], 1.e-12)
        change("original", -8.e-13)
        with self.assertRaisesRegex(ValueError, "paired GR"):
            self.audit(self.pair)
        change("original", 2.e-12)
        with self.assertRaisesRegex(ValueError, "control"):
            self.audit(self.pair)
