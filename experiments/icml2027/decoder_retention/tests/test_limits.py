"""No device, weights, training rows or framework imports."""

from pathlib import Path
import unittest
from unittest.mock import patch

from decoder_retention import (GIB, KEYS, MIB, WIDTHS, anchor, growth, plan, room,
                               screen, slot, slots, tape)
from decoder_retention.__main__ import render


class Limits(unittest.TestCase):
    def test_shapes_against_full_update(self):
        # Independent widths from the decoder recipe, one full 4,096-token cut.
        columns = dict(qkv=896*28, out=640*28, gate_up=4096*20+3712*8, down=640*28)
        for k, c in columns.items():
            self.assertEqual(slot((k,))["payload"], c*8192)
        down = slot(("down",))
        self.assertEqual(down["flops"], 8192*640*(2048*20+1856*8))
        self.assertEqual(slot(KEYS)["flops"], 8192*134676480)
        s = screen()
        self.assertEqual(s["total"], 3624087436787712)
        self.assertEqual(s["projections"], 564874098769920)
        self.assertEqual(s["decoder"], 586671057797120)
        self.assertEqual(plan(131072, KEYS)["per_rank_gemms"], 64*112)

    def test_rows_and_copies(self):
        for i, width in enumerate(WIDTHS):
            cuts = 32 << i
            for copies in range(3):
                p = plan(width, ("down",), copies=copies)
                self.assertEqual(p["row"], cuts*140*MIB)
                self.assertEqual(p["staged"], (cuts + bool(copies))*140*MIB)
                self.assertEqual(p["copied"], copies*2*cuts*140*MIB)
                self.assertEqual(p["read_write"], 2*p["copied"])
                self.assertEqual(p["per_rank_flops"], 4*width*35717120)
        self.assertEqual(plan(131072, ("down",))["read_write"], 35*GIB)
        self.assertEqual(plan(131072, KEYS)["read_write"], 337*GIB)

    def test_slot_edges(self):
        size = 140*MIB
        for copies in (0, 1, 2):
            for n in (0, 1, 16, 32):
                p = plan(131072, ("down",), copies=copies, slots=n)
                expected = size*(n + bool(n and copies))
                self.assertEqual(p["staged"], expected)
                self.assertEqual(slots(131072, ("down",), expected, copies=copies), n)
                if n:
                    self.assertEqual(slots(131072, ("down",), expected-1, copies=copies), n-1)
                else:
                    self.assertEqual(p["per_rank_flops"], 0)
        self.assertEqual(slots(131072, KEYS, 1024*GIB), 32)

    def test_envelope_and_tape(self):
        peak = anchor()
        c = peak["capacity"]
        self.assertEqual(c, 85019590656)
        cap = peak["slack"]
        for k, num in (("board", 968), ("reserved", 947)):
            self.assertLessEqual((cap + peak[k])*1000 + (k == "board"), num*c)
        self.assertTrue((cap+1+peak["board"])*1000 >= 968*c
                        or (cap+1+peak["reserved"])*1000 > 947*c)
        self.assertEqual(sum(tape().values()), (856+1308+280+560+560+280+700)*MIB)
        self.assertEqual([room(w)//sum(tape().values()) for w in WIDTHS], [8, 8, 7])
        for width in WIDTHS:
            g = growth(width)
            self.assertEqual(g["additional_weights"], 2*(134676480+98304000))
            self.assertEqual(room(width)+sum(g.values())+16*GIB, cap)
            self.assertEqual(slots(width, ("down",), room(width, 24)), width//4096)
            self.assertLess(slots(width, KEYS, room(width)), width//4096)
        self.assertEqual(room(131072, 80), 0)

    def test_expected_width_costs(self):
        # Distinct dyadic K/V intervals use n log2(n) / 2 segment copies.
        for i, w in enumerate(WIDTHS):
            n = w//4096
            tokens = (n*(5+i)//2 - 80)*4096
            delta = growth(w)
            self.assertEqual(delta["boundaries"], (n-32)*6*MIB + tokens*(512+4))
            self.assertEqual(delta["four_teacher_rows"], (n-32)*20*MIB)
            self.assertEqual(delta["hidden"], (n-32)*(10*MIB+4))

    def test_pin_and_guards(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"), self.assertRaises(ValueError):
            anchor()
        for w in (False, 65536, 131072., 131073):
            with self.assertRaises(ValueError):
                growth(w)
        for keys in ((), ("flat",), ("qkv", "qkv"), ["down"]):
            with self.assertRaises(ValueError):
                slot(keys)
        for opts in (dict(copies=3), dict(slots=True), dict(slots=-1), dict(slots=33)):
            with self.assertRaises(ValueError):
                plan(131072, KEYS, **opts)
        with self.assertRaises(ValueError):
            room(131072, -1)

    def test_published_markdown(self):
        expected = Path(__file__).resolve().parents[1] / "TABLES.md"
        self.assertEqual(render(), expected.read_text())
