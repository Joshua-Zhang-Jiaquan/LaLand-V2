"""Independent placements and byte commitments using generated inputs only."""

from collections import Counter
from hashlib import sha256
import json
import unittest

import numpy as np

from early_step.rows import Generated


# Explicit global link rosters. Smaller layouts use the prefix that fits their batch.
LINKS = (
    (0, 5, 10, 15, 16, 21, 26, 31),
    (1, 6, 11, 12, 17, 22, 27, 28),
    (2, 7, 8, 13, 18, 23, 24, 29),
    (3, 4, 9, 14, 19, 20, 25, 30),
)

# NumPy 1.26.4, independently constructed from LINKS and the protocol in ROWS.md.
PINS = {
    (1, False): "229c69ca42570493fab1252b16d25f5f1b9434c1011b8396636c0c4429156545",
    (2, False): "37e7d34f20123c95f927f6f96a19b80594d8212b58a78107492328ecf093c53c",
    (120, False): "247526307326942eb0f3a0a7b8a542f4c85aa2f7cc27c8ad1868f07950b904f5",
    (8835, False): "063aaab6dca9868f8c8590b146e422377f438ec8e734e29e4142d3edacd1b3a9",
    (8836, False): "1c3d84faf1266c20c7f294fd7a25580504c04c89d345a998e0a9f832ca9bd6b4",
    (8954, False): "7917283098e0f4f2a19febcbd6de2bcd275ab2e50fc799c66d97f5b6956fccdf",
    (1, True): "3e354b215a9bd95ebe26d5e7660ac0f2a310ce626996c57a4ace17c2d38cdc98",
    (2, True): "b7ee037a858c25ebf8356541a5bb166ef79714f9afa72a789896c23f85ec0032",
    (120, True): "00ae6e1485ac62bd440f468a36d1db28e0b4875acf61de506e599d3503dc52e1",
    (8835, True): "14cf8aa653ca0e577ad22f78cc1c6ac5c5df42ea132a57c0e9e9e3abc4c8242c",
    (8836, True): "fdcf81ef79b4536641eb78a3a5781afa69fd92b78f042c331630e656f64865f9",
    (8954, True): "2f996c8d63f9e52f81859e9f479318615c6fa44a080b9daf86c475cd4083df08",
}


def layout(step, tiny):
    packed = step <= 120
    phase = (step - (1 if packed else 8835)) % 4
    width = 128 if tiny else (16384 if packed else 65536)
    span = 16 if tiny else 64
    size = (4 if packed else 2) * (2 if tiny else 8)
    expected = [
        dict(task="linked", answers=[(width - span, width)])
        if i in LINKS[phase]
        else dict(task="plain", answers=[])
        for i in range(size)
    ]
    return packed, width, span, expected


def placements(rows, world, packed):
    # Equivalent to training.objective.placements via stable partition then transpose.
    order = list(range(len(rows)))
    if packed:
        order.sort(key=lambda i: bool(rows[i]["answers"]))
    slots = [order[i : i + world] for i in range(0, len(order), world)]
    return list(zip(*slots, strict=True))


class Rows(unittest.TestCase):
    def test_quotas_and_ranks(self):
        for start in (1, 8835):
            for tiny, world in ((False, 8), (True, 2)):
                for skip, n in ((0, 20), (20, 100)):
                    exposure = Counter()
                    visits = Counter()
                    for step in range(start + skip, start + skip + n):
                        data = Generated(step, tiny=tiny)
                        packed, width, span, expected = layout(step, tiny)
                        self.assertEqual(
                            (data.begin, data.width, data.batch), (0, width, len(expected))
                        )
                        self.assertIs(data.packed, packed)
                        rows = data.rows
                        self.assertEqual(rows, expected)
                        groups = placements(rows, world, packed)
                        self.assertEqual(len(groups), world)
                        self.assertEqual(
                            sorted(i for g in groups for i in g), list(range(data.batch))
                        )
                        slots = Counter()
                        for rank, members in enumerate(groups):
                            marked = [s for s, i in enumerate(members) if rows[i]["answers"]]
                            if packed:
                                self.assertEqual(marked, [3])
                                self.assertEqual(members[3], LINKS[(step - 1) % 4][rank])
                            else:
                                self.assertEqual(members, (rank, rank + world))
                                self.assertLessEqual(len(marked), 1)
                            for slot in marked:
                                slots[slot] += 1
                                exposure[rank, slot] += 1
                                visits[members[slot]] += 1
                        labels = sum(b - a for r in rows for a, b in r["answers"])
                        self.assertEqual(labels, (data.batch // 4) * span)
                        if packed:
                            self.assertEqual(slots, {3: world})
                        elif tiny:
                            self.assertEqual(slots, {((step - start) // 2) % 2: 1})
                        else:
                            self.assertEqual(slots, {0: 2, 1: 2})
                    self.assertEqual(visits, {i: n // 4 for i in range(data.batch)})
                    wanted = (3,) if packed else (0, 1)
                    self.assertEqual(
                        exposure,
                        {(r, s): n if packed else n // 4 for r in range(world) for s in wanted},
                    )

    def test_pinned_bytes(self):
        for (step, tiny), pin in PINS.items():
            data = Generated(step, tiny)
            packed, width, span, rows = layout(step, tiny)
            header = dict(
                version="early-step-v1",
                seed=42,
                step=step,
                tiny=tiny,
                packed=packed,
                width=width,
                rows=rows,
            )
            h = sha256((json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n").encode())
            for i, row in enumerate(rows):
                ids, mask = data.get(i)
                self.assertEqual((ids.dtype, mask.dtype), (np.int64, np.bool_))
                for array in (ids, mask):
                    self.assertEqual(array.shape, (width,))
                    self.assertTrue(array.flags.c_contiguous and array.flags.writeable)
                rng = np.random.Generator(np.random.PCG64([42, step, i]))
                initial = rng.integers(16, 96 if tiny else 248070, size=width, dtype=np.int64)
                flags = bytearray(width)
                if row["answers"]:
                    initial[-8 - span :] = initial[width // 8 :][: 8 + span]
                    flags[-span:] = [1] * span
                self.assertTrue(np.array_equal(ids, initial))
                self.assertEqual(mask.tobytes(), flags)
                h.update(initial.astype("<i8").tobytes())
                h.update(flags)
            self.assertEqual(h.hexdigest(), pin)
            self.assertEqual(data.digest(), pin)

    def test_no_retained_data(self):
        for step in (1, 8835):
            data = Generated(step, tiny=True)
            data.rows[0]["answers"].clear()
            for i in reversed(range(data.batch)):
                ids, mask = data.get(i)
                ids[:] = 0
                mask[:] = False
            self.assertTrue(data.get(0)[1].any())
            self.assertEqual(data.digest(), PINS[step, True])

    def test_reject_other_steps_modes_and_rows(self):
        for step in (0, 121, 8834, 8955, 10883, False, True, 2.0, "1", np.int64(1)):
            with self.assertRaises(ValueError):
                Generated(step)
        for tiny in (0, 1, None, np.bool_(True)):
            with self.assertRaises(ValueError):
                Generated(1, tiny)
        for step, tiny in PINS:
            data = Generated(step, tiny)
            for index in (-1, data.batch, False, 0.0, np.int64(0)):
                with self.assertRaises(IndexError):
                    data.get(index)
