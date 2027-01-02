"""Generated cursor, real dense vocabulary and index. No model or wall clocks."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import unittest

import numpy as np

from confirmation_training.binding import bind
from query_latency.request import _feed
from sketch_native import Adapter
from sketch_native.tests.test_native import source
import sketch_neural as neural
from sketch_neural.tests.test_capture import _Cursor, _Net, blocks
import sketch_service as original
import sketch_service_pair as pair
import sketch_stream_fast as fast
from stream_keys import online, service
from stream_keys.tests.test_online import generated

P, S, L = 16128, 33, 3840


def _emission(previous):
    logits = np.full(original.VOCAB, -90., np.float32)
    logits[:96] = np.linspace(-3., 2., 96)
    logits[(31 * int(previous) + 7) % 96] = 8.
    return source(logits)


class Net(_Net):
    def __init__(self):
        super().__init__()
        self.predecessors = []

    def logits(self, h):
        super().logits(h)
        self.predecessors.append(int(h[0, 0]))
        return _emission(self.predecessors[-1])


class Cursor(_Cursor):
    def __init__(self, owner):
        super().__init__()
        self._owner = owner
        self.net = owner._replica
        self._inner = self
        self.accepted, self.prefills = [], []

    def prefill(self, prefix):
        assert self.position == 0 and self.read is self.state is None
        ids = list(prefix)
        assert all(type(i) is int for i in ids)
        self.prefills.append(ids)
        pages = SimpleNamespace(size=lambda axis: len(ids) // 16)
        self.state = SimpleNamespace(last=ids[-1], keys=pages, copy_ids=pages,
                                     proposals=None, latent=None)
        self.position = len(ids)

    def append(self, token):
        super().append(token)
        self.accepted.append(token)


class Pool:
    def __init__(self):
        self._replica, self._current = Net(), None
        self.cursors, self.events, self.marks = [], [], []

    @contextmanager
    def open(self):
        assert self._current is None
        cursor = self._current = Cursor(self)
        self.cursors.append(cursor)
        try:
            yield cursor
        finally:
            cursor._inner = self._current = None

    def stamp(self):
        self.events.append(None if self._current is None else len(self._current.accepted))
        return 10 * len(self.events), 17 * len(self.events)

    def reader(self, transform, weights, *, fast):
        assert fast is True

        def mark(name):
            self.marks.append((name, len(self._current.accepted)))
        self.engine = online.Reader(transform, weights, fast=fast, mark=mark)
        return self.engine


def _fixture(bits, pool):
    # Private copies replace just the tensor conversion and the test clocks.
    def snapshot(hidden, width):
        assert width == 640
        return bits[hidden[..., 0].reshape(-1)]

    class Tap(neural._Tap):
        logits = bind(neural._Tap.logits, _bits=snapshot)

    class Active(service.Capture):
        emit = bind(neural.Capture.emit, _Tap=Tap)

    class Prompt(neural.Capture):
        prefill = bind(neural.Capture.prefill, _blocks=blocks, _bits=snapshot)

    digest = bind(service._prompt_digest, neural=SimpleNamespace(Capture=Prompt))
    control = bind(service.control, Capture=Active, _prompt_digest=digest)

    class Witness(service._Witness):
        prefix = bind(pair._Witness.prefix, _PREFIX=bind(service._prefix, Capture=Active))

    sketch = bind(original._sketch, stamp=pool.stamp, gc=SimpleNamespace(collect=lambda: None))
    route = bind(service._route, Capture=Active, _SKETCH=sketch, _READER=pool.reader)
    run = bind(service.run, _Witness=Witness, _route=route)
    return control, run, Active


def _saved(words, bits, adapter, transform, weights):
    # Compute predecessor states directly and GL with the separate lexical index.
    # Only native and GL columns are relevant for comparison with the new arm.
    previous = np.r_[0, words[P-L:P+S-1]]
    states = sha256(bits[previous].tobytes())
    emissions, native, gl = sha256(), [], []
    with original.Lexical(16384) as lex:
        lex.extend(words[:P], np.zeros(P, np.uint64))
        for i in range(P, P+S):
            e = _emission(words[i-1])
            _feed(emissions, e, e)
            row = adapter.project(e)
            law = original._gl(i, lex, row, transform, weights)
            token = int(words[i])
            base, score = row.observe(law, token)
            native.append([row.pred, base, 0, 1.])
            gl.append([int(score.pred[0]), float(score.nll[0])])
            lex.append(token, 0)
    return dict(native_calibrated=native, GL=gl, GR=[[0, 1.]] * S,
                emissions=emissions.hexdigest(), states=states.hexdigest(), maximum_law_error=0.)


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        words, bits, _, transform, weights, _ = generated()
        words[P+31:P+33] = [91, 92]
        words[P+S:] = np.iinfo(np.uint32).max
        words.setflags(write=False)
        cls.words, cls.args = words, (Adapter(), transform, weights)
        fast.warm()
        cls.saved = _saved(words, bits, *cls.args)
        cls.pool = Pool()
        ctl, run, cls.active = _fixture(bits, cls.pool)
        cls.control = ctl(cls.pool.open, *cls.args, words[:P], words[P:P+S], saved=cls.saved)
        cls.result = run(7, words, cls.pool.open, *cls.args, control=cls.control)

    def test_dispatch_and_boundaries(self):
        record = self.result["R0"]
        self.assertEqual((record["index_bytes"], record["path"]), (7295576, "R0"))
        self.assertEqual(record["cpu"], [10, 20, 30, 40, 50, 60])
        self.assertEqual(record["wall"], [17, 34, 51, 68, 85, 102])
        self.assertEqual(self.pool.events, [None, 0, 1, 8, 32, 33, None])
        self.assertEqual(record["serial"][0][2:], self.saved["GL"][0])
        self.assertEqual([row[2:] for row in record["serial"]], self.control["R0"])
        self.assertNotEqual(self.control["GL"][1:], self.control["R0"][1:])
        self.assertEqual((record["witness"]["prefills"], record["witness"]["emissions"]), (1, S))
        self.assertEqual(service.audit(self.result, 7, self.words, self.control), dict(law=0., R0=0.))
        self.assertEqual((self.result["slot"], self.result["domain"]), (1, 3))
        self.assertEqual(self.pool.engine.nbytes, 0)
        self.assertIsNone(self.pool._current)
        prompt, untimed, timed = self.pool.cursors
        self.assertEqual((prompt.prefills, prompt.accepted), ([], []))
        for cursor in (untimed, timed):
            self.assertEqual(cursor.prefills, [self.words[P-L:P].tolist()])
            self.assertEqual(cursor.accepted, self.words[P:P+S].tolist())
            self.assertEqual((cursor.position, cursor.commits), (L+S, 1))
            self.assertIsNone(cursor._inner)
        net = self.pool._replica
        self.assertEqual(net.predecessors, self.words[P-1:P+S-1].tolist() * 2)
        self.assertEqual(net.predecessors[-1], 91)
        denoise = [shape for k, shape in net.calls if k == "denoise"]
        self.assertEqual(denoise, [(1, 120, 32)] + [(1, 1, 32)] * (2*S))

    def test_phases_and_first_query(self):
        expected = dict(init=1, global_prefill=1, query_projection=S, global_retrieval=S,
                        global_lexical=S, commit=S, local_retrieval=32, local_lexical=32,
                        first_prediction=32, feedback=32, second_retrieval=32,
                        second_prediction=32, composition=32)
        marks = self.pool.marks
        self.assertEqual(Counter(k for k, _ in marks), expected)
        for k in expected:
            observed = [n for name, n in marks if name == k]
            start = int(k == "commit" or expected[k] == 32)
            self.assertEqual(observed, list(range(start, start+expected[k])))
        self.assertEqual([k for k, _ in marks[:6]],
                         ["init", "global_prefill", "query_projection",
                          "global_retrieval", "global_lexical", "commit"])

    def test_identity_and_receipt(self):
        future = self.words.copy()
        future[P+S:] = 0
        future.setflags(write=False)
        service.audit(self.result, 7, future, self.control)
        for i in range(16):
            case = service.identity(i, future)
            self.assertEqual((case["domain"], case["slot"], case["index"]), (i%4, i//4, i))
        self.assertRaises(ValueError, service.audit, self.result, 6, future, self.control)
        for field in ("emissions", "states"):
            control = dict(self.control, **{field: "f"*64})
            self.assertRaises(ValueError, service.audit, self.result, 7, future, control)
        changed = deepcopy(self.result)
        changed["R0"]["witness"]["reader"] = "optimized"
        self.assertRaises(ValueError, service.audit, changed, 7, future, self.control)

    def test_wrong_controls_and_malformed_even_with_rebound_receipt(self):
        w = self.words
        for field in ("GL", "R0"):
            ctl = deepcopy(self.control)
            ctl[field][0][1] += 1.e-4
            with self.assertRaisesRegex(ValueError, "start"):
                service.audit(self.result, 7, w, ctl)
        self.assertRaises(ValueError, service.audit, self.result, 7, w, self.saved)
        for key, value in (("index_bytes", 7333976), ("path", "GR"), ("hits", True),
                           ("cpu", list(range(1, 6))), ("wall", [1, 2, 3, 4, 5, 5]),
                           ("decision", 1), ("loss", 1)):
            result = deepcopy(self.result)
            r = result["R0"]
            del r["witness"]
            if key in ("decision", "loss"):
                r["serial"][32][2 if key == "decision" else 3] += value
                r.update(original.totals(r["serial"], w[P:P+S]))
            else:
                r[key] = value
            ref = service._reference(self.control, w[P:P+S])
            r["witness"] = pair._receipt("R0", service.identity(7, w), ref, r)
            self.assertRaises(ValueError, service.audit, result, 7, w, self.control)

    def test_wrong_cursor_or_order(self):
        with Pool().open() as cursor:
            grab = self.active(cursor)
            self.assertRaises(ValueError, grab.emit)
            self.assertRaises(ValueError, grab.prefill, self.words[:L-1])
            self.assertRaises(ValueError, grab.prefill, self.words[:L].astype(np.int32))
            self.assertIsNone(grab.prefill(self.words[P-L:P]))
            self.assertRaises(ValueError, grab.prefill, self.words[P-L:P])
            self.assertRaises(ValueError, grab.accept, 0)
            grab.emit()
            self.assertRaises(ValueError, grab.emit)
            grab.accept(0)
        with Pool().open() as cursor, online.Reader(*self.args[1:]) as engine:
            self.assertRaises(ValueError, service._prefix, engine, service.Capture(cursor),
                              self.words[:P])
            self.assertFalse(cursor.prefills)

    def test_production_bindings(self):
        witness = service._Witness(online.Reader, self.args[0])
        timed = service._route(witness)
        self.assertEqual(timed.__globals__["INDEX"], {"GR": 7295576})
        hooks = timed.__globals__["_sketch"].__globals__
        self.assertIs(hooks["Capture"], service.Capture)
        self.assertIs(hooks["stamp"], original.stamp)
        self.assertIs(original.Capture, neural.Capture)
        self.assertEqual(original.INDEX["GR"], 7333976)
        with Pool().open() as cursor, hooks["Reader"](*self.args[1:]) as engine:
            grab = hooks["Capture"](cursor)
            hooks["_gr_prefix"](engine, grab, self.words[:P])
            self.assertIs(engine._next, online._fast)
            self.assertEqual((engine.position, engine._crop.position), (P, 0))
            self.assertEqual(grab.position, L)
            self.assertFalse(cursor.net.calls)
        self.assertRaises(ValueError, witness.released)

    def test_saved_response_must_match(self):
        self.assertIsNot(self.control["GL"][0], self.saved["GL"][0])
        self.assertIsNot(self.control["native_calibrated"][0], self.saved["native_calibrated"][0])
        _, bits, *_ = generated()
        pool = Pool()
        ctl, _, _ = _fixture(bits, pool)
        for field, reason in (("states", "state witness"), ("emissions", "emission witness")):
            bad = dict(self.saved, **{field: "0"*64})
            with self.assertRaisesRegex(ValueError, reason):
                ctl(pool.open, *self.args, self.words[:P], self.words[P:P+S], saved=bad)
            self.assertIsNone(pool._current)
            self.assertIsNone(pool.cursors[-1]._inner)

    def test_reject_unexpected_carry(self):
        with Pool().open() as cursor:
            prefill = cursor.prefill

            def corrupt(ids):
                prefill(ids)
                cursor.state.latent = object()

            cursor.prefill = corrupt
            with self.assertRaisesRegex(ValueError, "carry"):
                service.Capture(cursor).prefill(self.words[P-L:P])
