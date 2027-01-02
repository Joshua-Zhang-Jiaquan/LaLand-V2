"""Explicit CPU-only generated F2 checks. Run separately from NumPy discovery."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from frozen_reader import prepared
from prepared_incremental.tests.test_prepared import generated
from prepared_inference.audit import same
from sketch_neural import BLOCK, LIMIT, PROMPT, Capture


class _Tiny(Capture):
    # Keep the 120-block prompt, full eight-block continuation and 32 alignment channels.
    _width, _vocab = 32, 96


def _expected(h):
    return h[..., :32].bfloat16().contiguous().view(torch.int16).numpy().view(np.uint16).copy()


def _mode():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


def _input():
    ids = np.random.default_rng(99).integers(0, 96, PROMPT + LIMIT, dtype=np.uint32)
    ids[PROMPT-16:PROMPT+48] = ids[32:96]
    return ids


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)
        self.net = generated().requires_grad_(False)
        self.ids = _input()

    def test_clean_commit_and_native_emission_bytes(self):
        prompt = self.ids[:PROMPT]
        emissions, rows = [], []
        with torch.inference_mode(), _mode(), prepared(self.net) as pool:
            # Independent ordinary cursor. Inspect its masked denoise in this
            # untimed oracle only. The capture path must never recompute it.
            with pool.reader() as ordinary:
                ordinary.prefill(map(int, prompt))
                prefill = ordinary.carry()
                for token in self.ids[PROMPT:]:
                    emissions.append(ordinary.emit())
                    inner = ordinary._get()
                    rot, plan, bank, _ = inner.read
                    h = inner.net.denoise(inner.y, inner.y.new_ones((1, 1)), rot, plan, bank)[0]
                    rows.append(_expected(h[:, 0, inner.position % BLOCK]))
                    ordinary.append(int(token))
                final = ordinary.carry()
            with pool.reader() as cursor:
                with self.assertRaisesRegex(ValueError, "geometry"):
                    Capture(cursor)
                reader = _Tiny(cursor)
                bits = reader.prefill(prompt)
                self.assertEqual((bits.shape, bits.dtype), ((PROMPT, 32), np.uint16))
                same(prefill, cursor.carry())
                for i, token in enumerate(self.ids[PROMPT:]):
                    old_net = cursor._get().net
                    e, row = reader.emit()
                    ref = emissions[i]
                    self.assertIs(old_net, cursor._get().net)
                    self.assertEqual(reader.position, PROMPT + i)
                    self.assertEqual(e.logits.dtype, ref.logits.dtype)
                    self.assertEqual(e.logits.tobytes(), ref.logits.tobytes())
                    self.assertEqual(replace(e, logits=None), replace(ref, logits=None))
                    for key in ("pointer", "log_keep", "log_copy"):
                        self.assertEqual(np.asarray(getattr(e, key), "<f8").tobytes(),
                                         np.asarray(getattr(ref, key), "<f8").tobytes())
                    np.testing.assert_array_equal(rows[i], row)
                    reader.accept(token)
                self.assertEqual(reader.position, PROMPT + LIMIT)
                same(final, cursor.carry())
            with self.assertRaises(RuntimeError):
                reader.emit()

    def test_prompt_mutations_and_per_block_mask(self):
        prompt = self.ids[:PROMPT]
        with torch.inference_mode(), _mode(), prepared(self.net) as pool:
            with pool.reader() as cursor:
                bits = _Tiny(cursor).prefill(prompt)
            # Start the changes at active slots, including a page boundary,
            # the end of a block and the next block's boundary symbol.
            for i in (0, 15, 16, 31, 32, 1985, PROMPT-1):
                other = prompt.copy()
                other[i:] = (other[i:] + 7) % 96
                with pool.reader() as cursor:
                    changed = _Tiny(cursor).prefill(other)
                np.testing.assert_array_equal(bits[:i+1], changed[:i+1])
                if i % BLOCK != BLOCK - 1:
                    self.assertFalse(np.array_equal(bits[i+1], changed[i+1]))

            # Hold the exclusive bank fixed and replace the unknown slots
            # independently inside all 120 blocks. Inspect the complete hidden
            # value including the copy features at every tested slot.
            with pool.reader() as cursor:
                net = cursor._get().net
                y = torch.tensor(prompt, dtype=torch.long, device="cpu").reshape(1, -1, BLOCK)
                rot = net.rotation(y, 0)
                plan, bank, *_ = net.prepare(y, rot, False, False, None, seeds=42)
                steps = y.new_ones(y.shape[:2])
                clean = net.denoise(y, steps, rot, plan, bank)[0]
                np.testing.assert_array_equal(_expected(clean).reshape(PROMPT, 32), bits)
                for slot in (0, 1, 15, 16, 30, 31):
                    masked = y.clone()
                    masked[..., slot:] = net.cfg.mask_id
                    hidden = net.denoise(masked, steps, rot, plan, bank)[0]
                    same(clean[:, :, :slot+1], hidden[:, :, :slot+1])


if __name__ == "__main__":
    unittest.main()
