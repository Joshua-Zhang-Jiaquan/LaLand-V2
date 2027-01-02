"""NumPy cursor checks. The actual generated F2 control is separate in model_fixture.py."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sketch_neural import BLOCK, LIMIT, PROMPT, Capture


class _Tensor(np.ndarray):
    def data_ptr(self):
        return self.ctypes.data

    def new_ones(self, shape):
        return np.ones(shape, dtype=self.dtype).view(_Tensor)


def blocks(x):
    return np.asarray(x, dtype=np.int64).reshape(1, PROMPT // BLOCK, BLOCK).view(_Tensor)


def snapshot(x, width):
    return np.array(x[..., :width].reshape(-1, width), np.uint16, copy=True)


class _Net:
    cfg = SimpleNamespace(d_model=640, text_vocab=248070, max_seq=4096, block_size=32,
                          page_size=16, mask_id=248319, decoder="ar", location="local",
                          retrieval="lexical", memory="additive", correction="surviving",
                          alignment=True, hierarchy=False, rounds=2)
    training = False
    copy_head = object()

    def __init__(self):
        self.calls = []
        self.last = None
        self.fail = None

    def rotation(self, blocks, offset):
        assert offset == 0
        self.calls.append(("rotation", blocks.shape))
        return object()

    def prepare(self, y, rot, ck, labels, past, *, seeds):
        assert seeds == 42 and not ck and not labels and past is None
        self.calls.append(("prepare", y.shape))
        pages = SimpleNamespace(size=lambda axis: y.size // 16)
        carry = SimpleNamespace(keys=pages, copy_ids=pages, last=y.ravel()[-1],
                                proposals=None, latent=None)
        plan = np.r_[0, y[0, :-1, -1]].reshape(1, -1, 1)
        return plan, (0,) * 6, None, None, carry

    def denoise(self, y, steps, rot, plan, bank):
        self.calls.append(("denoise", y.shape))
        assert steps.shape == y.shape[:2] and (steps == 1).all()
        if self.fail == "denoise":
            raise RuntimeError("injected denoise failure")
        # Visible channels expose only the predecessor. Poison alignment to
        # catch an incorrect channel cut or a premature truncation.
        shifted = np.concatenate((plan, y[..., :-1]), -1)
        out = np.full((*y.shape, 672), 65535, np.uint16).view(_Tensor)
        out[..., :640] = shifted[..., None]
        return out, None, None

    def logits(self, h):
        self.calls.append(("logits", h.shape))
        assert h.shape == (1, 672) and np.all(h[:, 640:] == 65535)
        if self.fail == "logits":
            raise RuntimeError("injected logits failure")
        self.last = object()
        return self.last


class _Cursor:
    def __init__(self):
        self.net = _Net()
        self._owner = SimpleNamespace(_replica=self.net)
        self.vocab = self.net.cfg.text_vocab
        self.position = 0
        self.state = self.read = None
        self.y = np.full((1, 1, BLOCK), self.net.cfg.mask_id, np.int64).view(_Tensor)
        self.commits = 0

    def _get(self):
        return self

    def emit(self):
        if self.read is None:
            self.read = np.array([[[self.state.last]]])
        h, _, _ = self.net.denoise(self.y, self.y.new_ones((1, 1)), None, self.read, (0,) * 6)
        slot = (self.position + (self.net.fail == "slot")) % BLOCK
        return self.net.logits(h[:, 0, slot])

    def append(self, token):
        slot = self.position % BLOCK
        self.y[0, 0, slot] = token
        if self.net.fail == "append":
            raise RuntimeError("injected commit failure")
        if slot == BLOCK - 1:
            self.commits += 1
            self.state = SimpleNamespace(last=token)
            self.y.fill(self.net.cfg.mask_id)
            self.read = None
        self.position += 1


class Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("sketch_neural._blocks", blocks))
        self.enterContext(patch("sketch_neural._bits", snapshot))
        self.cursor = _Cursor()
        self.net = self.cursor.net
        self.capture = Capture(self.cursor)
        self.prompt = np.arange(1, PROMPT + 1, dtype=np.uint32)

    def test_one_pass_and_every_slot(self):
        bits = self.capture.prefill(self.prompt)
        self.assertEqual(bits.shape, (PROMPT, 640))
        self.assertEqual(bits.dtype, np.uint16)
        self.assertTrue(np.all(bits == np.arange(PROMPT)[:, None]))
        self.assertEqual(self.net.calls, [(k, (1, 120, 32))
                                          for k in ("rotation", "prepare", "denoise")])
        for i in range(LIMIT):
            emission, row = self.capture.emit()
            self.assertIs(emission, self.net.last)
            self.assertEqual(self.capture.position, PROMPT + i)
            self.assertEqual(self.cursor.commits, i // BLOCK)
            self.assertEqual(row.shape, (1, 640))
            self.assertTrue((row == PROMPT + i).all())
            self.assertTrue(self.capture.pending)
            self.assertIs(self.cursor.net, self.net)
            self.capture.accept(PROMPT + i + 1)
            self.assertFalse(self.capture.pending)
        self.assertEqual(self.cursor.commits, 8)
        self.assertEqual(self.capture.position, 4096)
        self.assertEqual(self.net.calls[3:], [("denoise", (1, 1, BLOCK)), ("logits", (1, 672))] * LIMIT)
        with self.assertRaises(ValueError):
            self.capture.emit()

    def test_preparation_and_emit_failures_restore_cursor(self):
        self.net.fail = "denoise"
        with self.assertRaises(RuntimeError):
            self.capture.prefill(self.prompt)
        self.assertIsNone(self.cursor.state)
        self.assertEqual(self.capture.position, 0)
        self.net.fail = None
        self.capture.prefill(self.prompt)
        for failure in ("denoise", "logits", "slot"):
            self.net.fail = failure
            with self.assertRaises((ValueError, RuntimeError)):
                self.capture.emit()
            self.assertIs(self.cursor.net, self.net)
            self.assertIsNone(self.cursor.read)
            self.assertFalse(self.capture.pending)
            self.assertEqual(self.capture.position, PROMPT)
        self.net.fail = "append"
        self.capture.emit()
        read = self.cursor.read
        with self.assertRaises(RuntimeError):
            self.capture.accept(9)
        self.assertIs(self.cursor.read, read)
        self.assertTrue(self.capture.pending)
        self.assertTrue((self.cursor.y == self.net.cfg.mask_id).all())
        self.net.fail = None
        self.capture.accept(9)
        self.assertEqual(self.capture.position, PROMPT + 1)

    def test_order_bounds_and_masks(self):
        with self.assertRaises(ValueError):
            self.capture.emit()
        for ids in (self.prompt[:-1], self.prompt.astype(float), np.ma.array(self.prompt),
                    np.full(PROMPT, -1), np.full(PROMPT, self.capture.vocab)):
            with self.assertRaises(ValueError):
                self.capture.prefill(ids)
        self.assertEqual(self.net.calls, [])
        self.capture.prefill(self.prompt)
        with self.assertRaises(ValueError):
            self.capture.prefill(self.prompt)
        with self.assertRaises(ValueError):
            self.capture.accept(3)
        self.cursor.y[..., 31] = 8
        with self.assertRaisesRegex(ValueError, "masks"):
            self.capture.emit()
        self.cursor.y.fill(self.net.cfg.mask_id)
        self.capture.emit()
        with self.assertRaises(ValueError):
            self.capture.emit()
        for value in (True, -1, 0.5, self.capture.vocab):
            with self.assertRaises(ValueError):
                self.capture.accept(value)
        self.capture.accept(np.uint32(10))
        self.assertIs(self.cursor.net, self.net)
        self.cursor.position += 1
        with self.assertRaises(ValueError):
            self.capture.emit()


if __name__ == "__main__":
    unittest.main()
