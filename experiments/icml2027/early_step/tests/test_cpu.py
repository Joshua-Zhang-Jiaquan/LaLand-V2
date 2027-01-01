"""Audit the generated CPU record against a second accounting of losses and placement."""
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from early_step.rows import Generated


class EarlyCPU(TestCase):
    def test_two_ranks_and_both_policies(self):
        data = Path(__file__).resolve().parents[1].joinpath("cpu.json").read_bytes()
        self.assertEqual(sha256(data).hexdigest(), "6694177260096b2ed1c83e845436c37a68db116c3b03aa583f1566784461be87")
        r = json.loads(data)
        self.assertEqual((r["arm"], r["seed"], r["training_credit"]), ("D2", 42, 0))
        self.assertTrue(r["stream_candidate_exact"])
        for key in ("initial", "teacher"):
            self.assertEqual(r["packed"][key], r["stream"][key])
        for key, start, b in (
            ("packed", 1, 8), ("stream", 8835, 4), ("stream_linked_second", 8837, 4),
        ):
            block = r[key]
            self.assertTrue(block["restart_exact"])
            self.assertEqual(block["initial"], r["packed"]["initial"])
            self.assertEqual(block["teacher"], r["packed"]["teacher"])
            self.assertEqual(len(block["updates"]), 2)
            for count, u in enumerate(block["updates"], 1):
                step = count - 1 + start
                source = Generated(step, tiny=True)
                self.assertEqual(u["step"], step)
                self.assertEqual(u["data"], source.digest())
                plain = [i for i, z in enumerate(source.rows) if not z["answers"]]
                linked = [i for i, z in enumerate(source.rows) if z["answers"]]
                v, after = u["metrics"], u["after"]
                self.assertEqual((v["width"], v["batch"], v["answer_count"]), (128, b, 4*b))
                self.assertEqual(after["count"], count)
                self.assertEqual(after["moments"]["tensors"], 3*after["trainable"])
                self.assertEqual(v["packed"], [12, 1024, 65] if b == 8 else None)
                expected = .95*v["denoise"] + .05*v["answers"] + .01*v["state_loss"]
                self.assertAlmostEqual(v["objective"], expected, places=12)
                self.assertTrue(0 < v["grad"] < 1)
                self.assertEqual(len(u["ranks"]), 2)
                for i, rank in enumerate(u["ranks"]):
                    placements = [plain[i::2] + [linked[i]]] if b == 8 else [[i], [i+2]]
                    self.assertEqual([z["members"] for z in rank], placements)
                    for x in rank:
                        self.assertEqual(x["seeds"], [42 + step*64 + j for j in x["members"]])
                    self.assertEqual(rank[-1]["gradient"], after["clipped"])
                if b == 4:
                    self.assertEqual(linked, [step - 8835])
                    self.assertEqual(linked[0] // 2, int(start == 8837))
                    self.assertNotEqual(u["ranks"][0][0]["gradient"], u["ranks"][1][0]["gradient"])
