import unittest

from window_groups.geometry import GROUPS, estimate, layout


class Geometry(unittest.TestCase):
    def test_s35(self):
        for g, calls in zip(GROUPS, (39936, 19968, 9984, 4992), strict=True):
            x = estimate(g)
            self.assertEqual(x["calls_per_update"]["total"], calls)
            self.assertEqual(x["calls_per_update"]["forward"], 28 * 8 * 128 // g)
            self.assertEqual(x["calls_per_update"]["recompute"], 22 * 8 * 128 // g)
            self.assertEqual(x["attention_matrix_flops_per_update"], 185381525913600)
            self.assertEqual(
                x["visible_pairs_per_sequence_head"], sum(min(1024, i + 1) for i in range(16384))
            )
            self.assertEqual(x["rectangle_pairs_per_sequence_head"], 16384 * 1151)
            self.assertEqual(
                x["rank_group_bytes"]["packed_qkv"] * x["calls_per_rank_per_layer"], 385613824
            )
            self.assertEqual(x["rank_layer_bytes"]["saved_qkv_output_bias_lse"], 622985216)

    def test_uneven_tiles_and_cache(self):
        for group in GROUPS:
            p = layout(2, 4, 2, 69, 8, 78, 17, 4, group, itemsize=4, cpu=True)
            self.assertEqual((p.pad, p.tail, p.tiles, p.width), (7, 3, 18, 20))
            self.assertEqual(p.calls, len(range(0, 18, group)))
            self.assertIsNone(layout(1, 2, 1, 3, 8, 8, 8, 3, group, itemsize=4, cpu=True))

    def test_caps(self):
        opts = dict(
            b=4,
            h=10,
            kv=2,
            n=16384,
            d=64,
            length=16384,
            window=1024,
            tile=128,
            group=8,
            itemsize=2,
            cpu=False,
        )
        for changes in (
            dict(tile=1),
            dict(group=True),
            dict(group=3),
            dict(group=32),
            dict(kv=3),
            dict(length=17408),
            dict(length=16383),
            dict(cpu=True),
            dict(itemsize=4),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                layout(**dict(opts, **changes))
