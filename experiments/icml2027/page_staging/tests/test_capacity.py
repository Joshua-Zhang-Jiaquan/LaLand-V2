"""Check the byte envelopes one block at a time, using no tensor runtime."""

import unittest

from page_staging.capacity import SPANS, bound


class CapacityTest(unittest.TestCase):
    def test_static_grid(self):
        for n in SPANS:
            for b in (1, 8):
                for served in (False, True):
                    prompt = n - (256 if served else 0)
                    payload = b * 16 * 4 * 64 * 2 * 2
                    old = 0
                    # Count visible prefix requests pointing before this chunk.
                    for p in range(0, prompt, 32):
                        origin = p // 4096 * 4096
                        if origin:
                            old += 2
                            if p == origin:
                                old += 1
                    row = bound(n, b, served)
                    self.assertEqual(row.prompt_fetch_limit, old * 22 * payload)
                    generated = sum(3 for p in range(prompt, n, 32))
                    self.assertEqual(row.decode_fetch_limit, generated * 22 * payload)
                    self.assertEqual(
                        row.decode_without_reuse_limit, 3 * (n - prompt) * 22 * payload
                    )
                    self.assertEqual(row.external_history, 22 * n // 16 * payload)
                    self.assertEqual(row.local_history, 14 * n // 16 * payload)
                    self.assertEqual(row.local_writes, row.local_history)
                    self.assertEqual(row.external_writes, row.external_history)
                    self.assertEqual(row.all_layers_one_bank, 3 * 36 * payload)
                    self.assertEqual(row.all_layers_one_partial, 31 * 36 * payload // 16)

    def test_full_scale(self):
        row = bound(524288, 8, True)
        self.assertEqual(row.local_history, 56 << 30)
        self.assertEqual(row.external_history, 88 << 30)
        self.assertEqual(row.all_layers_one_bank, (27 << 19))
        self.assertEqual(row.decode_fetch_limit, 66 << 20)
        self.assertEqual(row.decode_without_reuse_limit, 2112 << 20)

    def test_reject(self):
        for cells in [
            (524288, 0, True),
            (524288, 2, True),
            (1024, 8, False),
            (65536, 8, 1),
            (65536, True, True),
            (65536.0, 8, False),
        ]:
            with self.assertRaises(ValueError):
                bound(*cells)
