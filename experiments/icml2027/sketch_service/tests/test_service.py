"""Generated serial smoke checks, including post-forecast target access."""

from contextlib import contextmanager, nullcontext
import copy
import unittest
from unittest.mock import patch

import numpy as np

from joint_postings import built
from sketch_native.tests.test_native import source
from sketch_stream.tests.test_stream import generated
from sketch_service import (Adapter, INDEX, LOCAL_PROMPT, PATHS, PROMPT, STEPS,
                            VOCAB, identity, schedule, timed)
from sketch_service.oracle import audit, run


class Cursor:
    vocab = VOCAB

    def __init__(self, x):
        self.x, self.position = x, 0
        self._waiting = False

    def prefill(self, ids):
        assert self.position == 0
        assert np.array_equal(list(ids), self.x[PROMPT-LOCAL_PROMPT:PROMPT])
        self.position = LOCAL_PROMPT

    def emit(self):
        assert not self._waiting
        self._waiting = True
        logits = np.full(VOCAB, -100., np.float32)
        logits[:96] = np.linspace(-2., 2., 96)
        logits[(71*self.position) % 96] = 6.
        return source(logits)

    def append(self, word):
        assert self._waiting
        assert word == self.x[PROMPT+self.position-LOCAL_PROMPT]
        self._waiting = False
        self.position += 1


class Spy:
    def __init__(self, cursor):
        self.cursor = cursor

    @property
    def position(self):
        return self.cursor.position

    def prefill(self, x):
        self.cursor.prefill(x)
        return self.bits[:LOCAL_PROMPT]

    def emit(self):
        return self.cursor.emit(), self.bits[self.position:self.position+1]

    def accept(self, word):
        self.cursor.append(word)


@contextmanager
def small(bits):
    class Sim(Spy):
        pass
    Sim.bits = bits
    with patch("sketch_service.Capture", Sim), patch("sketch_service.oracle.Capture", Sim):
        yield


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, bits, _, t, w, _ = generated()
        x[PROMPT+32] = 162  # novel final acceptance needs a column only in the padding
        x.setflags(write=False)
        cls.x, cls.bits = x, bits
        cls.args = Adapter(), t, w

        def fresh():
            return nullcontext(Cursor(x))
        with small(bits), built() as lib:
            cls.block = run(0, x, fresh, fresh, lib, *cls.args)

    def test_full_session(self):
        b = self.block
        self.assertEqual([r["path"] for r in b["runs"]], ["N4", "C16", "GR", "GL"])
        self.assertEqual({r["path"]: r["index_bytes"] for r in b["runs"]}, INDEX)
        self.assertLessEqual(audit(b, 0, self.x)["loss"], 1.e-12)
        self.assertEqual(b["control"]["native_calibrated"][0][0], 0)
        self.assertEqual(len(b["control"]["GR"]), STEPS)

    def test_future_untouched(self):
        changed = self.x.copy()
        changed[PROMPT+STEPS:] = np.iinfo(np.uint32).max
        changed.setflags(write=False)
        self.assertEqual(identity(0, changed), identity(0, self.x))
        audit(self.block, 0, changed)
        changed = changed.copy()
        changed[PROMPT+STEPS-1] = 0
        changed.setflags(write=False)
        with self.assertRaisesRegex(ValueError, "block"):
            audit(self.block, 0, changed)

    def test_reject_corruption(self):
        for key, value in (("path", "GL"), ("index_bytes", 1), ("hits", -1), ("wall", [4]*6)):
            b = copy.deepcopy(self.block)
            b["runs"][0][key] = value
            with self.assertRaises(ValueError):
                audit(b, 0, self.x)
        b = copy.deepcopy(self.block)
        b["control"]["GL"][1][1] += .001
        with self.assertRaisesRegex(ValueError, "sketch"):
            audit(b, 0, self.x)

    def test_schedule(self):
        data = tuple(schedule())
        self.assertEqual(sorted(q[2] for q in data), list(range(16)))
        for j in range(4):
            for d in range(4):
                self.assertEqual({order[j] for domain, _, _, order in data if domain == d},
                                 set(PATHS))

    def test_late_labels(self):
        x, bits = self.x, self.bits
        for name in ("GL", "GR"):
            class Late:
                shape, dtype = (STEPS,), np.dtype(np.uint32)
                def __len__(self):
                    return STEPS

                def __getitem__(self, i):
                    if i >= STEPS:
                        raise IndexError
                    # For the untimed totals() check every acceptance is complete.
                    if cursor.position < LOCAL_PROMPT + STEPS:
                        assert cursor.position == LOCAL_PROMPT+i and cursor._waiting
                    return x[PROMPT+i]

            cursor = Cursor(x)
            with small(bits):
                result = timed(lambda: nullcontext(cursor), None, *self.args, name, x[:PROMPT], Late())
            expected = next(q for q in self.block["runs"] if q["path"] == name)
            self.assertEqual(result["serial"], expected["serial"])
