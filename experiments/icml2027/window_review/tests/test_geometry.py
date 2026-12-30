import unittest
from unittest.mock import patch

from window_review import certificate as c


class Geometry(unittest.TestCase):
    def test_source_and_protocol(self):
        report = c.certificate()
        self.assertEqual(report["checks"]["packed"]["calls_per_layer"], 64)
        self.assertEqual(report["max_previous_ids"], 28645)
        limits = [report["spans"][str(n)] for n in c.CAPS]
        self.assertEqual(
            [x["development_net_ceiling_per_language"] for x in limits], [20, 8, 4, 2, 0]
        )
        self.assertEqual(limits[-1]["mixed_depth_bins"], [0])
        self.assertEqual(limits[-1]["unreachable_depth_bins"], list(range(1, 10)))
        with patch.object(c, "PIN", "0" * 64), self.assertRaises(ValueError):
            c.certificate()

    def test_every_cache_length_and_tile_remainder(self):
        # Exercise both sides of the SDPA switch. The second sweep covers all 128 tails.
        for past in range(c.WINDOW):
            c.append(1, past, c.WINDOW - past)
            c.append(2, past, c.WINDOW - past + 1)

    def test_lost_past_and_future_bit_fail(self):
        for bit in (0, c.WINDOW):
            masks = (c.FORWARD[0] ^ (1 << bit), *c.FORWARD[1:])
            with patch.object(c, "FORWARD", masks), self.assertRaises(ValueError):
                c.append(4, 4096, 256)

    def test_development_geometry_matches_floating_point_placement(self):
        for n in c.CAPS:
            slots = n // (256 if n == 524288 else 128) - 3
            positions = [128 * int((0.5 + j % 10) / 10 * slots) for j in range(20)]
            visible = sum(p + 11 >= n - 32 - c.REACH for p in positions)
            self.assertEqual(visible, c.gaps(n)["development_net_ceiling_per_language"])


if __name__ == "__main__":
    unittest.main()
