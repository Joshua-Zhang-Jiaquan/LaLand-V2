import struct
import unittest
from source_65.inputs import WIDTH, last_aligned, opportunity, region


class TestCuts(unittest.TestCase):
    def test_unaligned_occurrence_does_not_hide_previous(self):
        data = b"1234" + "abcd".encode() + b"1234" + b"z1234zzz"
        self.assertEqual(last_aligned(data, b"1234", 5), 2)
        self.assertEqual(last_aligned(data, b"1234", 2), 0)
        self.assertEqual(last_aligned(data, b"1234", 0), -1)

    def test_continuation_vs_earlier_cue(self):
        source = list(range(WIDTH))
        cut = WIDTH - 256
        source[10:42] = source[cut : cut + 32]
        source[WIDTH - 4096 : WIDTH - 4096 + 16] = source[cut - 8 : cut + 8]
        flags = opportunity(struct.pack(f"<{WIDTH}I", *source))
        self.assertEqual(flags[0], ("earlier", "4K"))
        self.assertEqual(flags[1:], [("absent", "absent")] * 7)
        self.assertEqual(region(WIDTH - 4097), "16K_only")
        self.assertEqual(region(WIDTH - 16384), "16K_only")

    def test_adjacent_evidence_and_overlap(self):
        x = struct.pack("<6I", 1, 1, 1, 1, 1, 1)
        self.assertEqual(last_aligned(x, x[:12], 3), 0)
        self.assertEqual(last_aligned(x, x[:12], 2), -1)
