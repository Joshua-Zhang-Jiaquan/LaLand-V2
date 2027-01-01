"""Independent geometry and adverse timing checks. No model or tensor imports."""

from hashlib import sha256
import json
from math import prod
from pathlib import Path
from runpy import run_path
from unittest import TestCase
from unittest.mock import patch

from predictive_work import row
from replay_work import conversions, decoder, totals, vocabulary, work
from replay_work.__main__ import MARKERS, PRIOR, ROOT, hurdle, isolated, render, timing


class Work(TestCase):
    def test_independent_segment_account(self):
        parts = totals()
        self.assertEqual(sum(map(sum, parts.values())), 3_624_087_436_787_712)
        for ordinary in (True, False):
            labels = ([4096]*32 if ordinary else [0]*31 + [64])
            expected = row("D2", [(4096, y) for y in labels])
            observed = work(int(ordinary), int(not ordinary))
            self.assertEqual(sum(map(sum, observed.values())), sum(expected.values()))
            self.assertEqual(observed["Frozen encoder"], (expected["teacher"], 0, 0))
            self.assertEqual(sum(observed["Vocabulary projections"]), sum(labels)*4*127339520)
            self.assertEqual(observed["Two state transitions"][1],
                             32*2*(4096*665600 + 640))
        for bad in ((True, 2), (1, -1), (0, 0.0)):
            with self.assertRaises(ValueError):
                work(*bad)

    def test_shapes_and_owned_copies(self):
        # From the static Cut fixture. Last stride 672 does not change dy payload.
        arrays = [(4, 128, 32, 640), (4, 128, 2, 128, 65),
                  (2, 128, 2, 48, 64), (2, 128, 2, 48, 64),
                  (4, 128, 32, 32), (4, 128, 32, 32),
                  (4, 128, 32), (1, 128), (1, 128, 160, 80)]
        n = sum(map(prod, arrays))
        counts = decoder()
        self.assertEqual(sum(x for x, b in counts.values()), 64*(9+10+2+4+197))
        self.assertEqual(sum(b for x, b in counts.values()), 64*(2*n+prod(arrays[0])+571560452))
        self.assertEqual(counts["Independent input gradient clones"][1],
                         64*sum(map(prod, arrays[:4])))
        self.assertEqual(counts["Independent parameter gradient clones"], (64*197, 64*134730880*4))

    def test_rotation_and_sparse_tiles(self):
        # Enumerate the 8-update rotation and explicit tile widths.
        for shift in range(8):
            linked = {(shift+2*j)%8 + (j//2)*8 for j in range(4)}
            seen = []
            for r in range(8):
                kinds = [index in linked for index in (r, r+8)]
                self.assertLessEqual(sum(kinds), 1)
                tiles = []
                for sparse in kinds:
                    tiles += ([0]*31+[64]) if sparse else [256]*512
                v = vocabulary(any(kinds))
                self.assertEqual(v["visits"], len(tiles)*2)
                self.assertEqual(v["active"], sum(map(bool, tiles)))
                self.assertEqual(v["empty"], tiles.count(0))
                self.assertEqual(v["logits"], sum(tiles)*248070*8)
                self.assertEqual(v["table_grad"], v["active"]*248320*256*4)
                self.assertEqual(v["cast_bytes"], 248070*256*4)
                seen.append(v)
            self.assertEqual(sum(v["active"] for v in seen), 6148)
            self.assertEqual(sum(v["empty"] for v in seen), 124)

    def test_per_row_cast_sensitivity(self):
        counts = conversions()
        ref = run_path(str(ROOT/"row_projection/traffic.py"))["geometry"](131072)
        self.assertEqual(counts["Decoder"]["old"], ref["baseline_casts"])
        self.assertEqual(counts["Decoder"]["cached"], ref["cache_casts"])
        self.assertEqual(counts["Decoder"]["read"], ref["omitted_master_read_bytes"])
        self.assertEqual(counts["Decoder"]["write"], ref["omitted_cast_write_bytes"])
        self.assertEqual(counts["Teacher"]["live"], 196608000)
        self.assertEqual(counts["Teacher"]["old"] - counts["Teacher"]["cached"], 4960)

    def test_hurdles(self):
        decoder_s, scratch_s = isolated()
        self.assertAlmostEqual(64*decoder_s, 11.322687618)
        self.assertAlmostEqual(64*scratch_s, .037977811)
        for target in MARKERS:
            budget = 2097152/target
            self.assertEqual(hurdle(budget, target), (budget, 0., 0.))
            self.assertEqual(hurdle(budget/2, target), (budget, 0., 0.))
            self.assertAlmostEqual(hurdle(2*budget, target)[2], 0.5)
        for invalid in (0, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                hurdle(invalid, MARKERS[0])

    def test_timing_scope(self):
        with self.assertRaises(ValueError):
            timing(ROOT/"stable_device/timing.json", "0"*64)
        with self.assertRaises(ValueError):
            render(ROOT/"stable_device/timing.json", PRIOR)
        # A mocked independent run has the same clocks but a different launcher.
        baseline = json.loads((ROOT/"stable_device/timing.json").read_bytes())
        baseline["summary"]["launcher_seconds"] += 1
        baseline["receipt"] = "a"*64
        fake = Path("mock")
        original = Path.read_bytes
        for success in (True, False):
            if not success:
                baseline["summary"]["first_two"][0]["state"] = False
                baseline["summary"].update(matches_arithmetic=False, usable_for_feasibility=False)
            data = json.dumps(baseline).encode()
            with patch.object(Path, "read_bytes", lambda p: data if p == fake else original(p)):
                args = (fake, sha256(data).hexdigest())
                if success:
                    self.assertIn("Supplied replay timing", render(*args))
                else:
                    with self.assertRaises(ValueError):
                        render(*args)
