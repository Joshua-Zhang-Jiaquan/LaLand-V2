"""Generated, balanced document pairs for the frozen contextual transfer."""

from copy import deepcopy
import json
import unittest

import numpy as np

from context_inference import CONTROLS, DOMAINS, ORIGINAL, READERS, summarize, verify_archive


def fixture():
    loss = {k: np.full((64, 256), 2.) for k in READERS}
    loss["native"] += .25
    loss["edit"] += .125
    loss["cache"] += 1.e-11
    loss["complete"] += .009
    loss["shared"] -= .125
    loss["calibrated"] += ((np.arange(64) * 53 % 71 - 32) / 256)[:, None]
    hit = {k: np.zeros((64, 256), bool) for k in READERS}
    hit["contextual"][:, :4] = True
    hit["context_alternative"][:, 4:8] = True
    hit["native"][:, 2:14] = True
    hit["calibrated"][:47, :16] = True
    return loss, hit


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = summarize(*fixture())

    def test_both_holm_families_and_gate(self):
        r = self.result
        self.assertEqual(r["primary"], list(CONTROLS))
        self.assertEqual(r["reproduction"]["primary"], list(ORIGINAL))
        self.assertEqual(r["comparison"]["native"]["p"], 1 / 100001)
        self.assertEqual(r["comparison"]["native"]["holm"], 7 * (1 / 100001))
        self.assertEqual(r["reproduction"]["comparison"]["native"]["holm"], 6 * (1 / 100001))
        self.assertEqual(r["comparison"]["native"]["ci95"], [.25, .25])
        passed = {k for k, x in r["comparison"].items() if x["passes"]}
        self.assertEqual(passed, {"native", "edit"})
        self.assertLess(r["comparison"]["complete"]["holm"], .05)
        self.assertEqual(r["comparison"]["shared"]["losses"], 64)
        self.assertEqual(r["comparison"]["cache"]["ties"], 64)
        self.assertEqual(r["comparison"]["context_alternative"]["p"], 1.)
        a = r["accuracy_differences"]["native"]
        self.assertNotIn("passes", a)
        self.assertEqual((a["wins"], a["losses"], a["ties"]), (0, 64, 0))
        self.assertEqual(r["accuracy_points"]["native"]["mean"], -3.125)

    def test_counts_are_paired_by_target(self):
        r = json.loads(json.dumps(self.result, allow_nan=False))
        self.assertEqual(r["domain_counts"], [16] * 4)
        self.assertEqual(r["positions"], 16384)
        self.assertEqual(r["change"]["native"], dict(correct=768, added=128, lost=640))
        self.assertEqual(r["change"]["context_alternative"],
                         dict(correct=256, added=256, lost=256))
        self.assertEqual(r["accuracy_differences"]["context_alternative"]["ties"], 64)
        for k, level in r["change"].items():
            for field, expected in level.items():
                self.assertEqual(sum(r["domain_changes"][g][k][field] for g in DOMAINS), expected)

    def test_archived_draw_order(self):
        # Independent scalar reference. Sample the values rather than integer row IDs.
        a = (np.arange(64) * 53 % 71 - 32) / 256
        r = self.result["comparison"]["calibrated"]
        self.assertEqual(r["p"], 19856 / 100001)
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (34, 29, 1))
        self.assertEqual(r["domains"], [float(a[j::4].mean()) for j in range(4)])
        rng = np.random.default_rng(177313)
        b = np.zeros(20_000)
        for j in range(4):
            b += rng.choice(a[j::4], size=(20_000, 16)).sum(1)
        self.assertEqual(r["ci95"], np.quantile(b / 64, [.025, .975]).tolist())
        self.assertEqual(self.result["accuracy_points"]["calibrated"]["ci95"],
                         [-3.7109375, -2.34375])

    def test_reproduction_gate(self):
        archive = deepcopy(self.result["reproduction"])
        archive["nll"]["extra"] = 4.
        archive["secondary"] = {}
        self.assertTrue(verify_archive(self.result, archive))
        self.assertEqual(summarize(*fixture(), archive=archive), self.result)
        with self.assertRaises(ValueError):
            verify_archive(self.result, json.dumps(archive).encode())
        for key in self.result["reproduction"]:
            bad = dict(archive)
            del bad[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_archive(self.result, bad)
        archive["comparison"]["native"]["holm"] = self.result["comparison"]["native"]["holm"]
        with self.assertRaises(ValueError):
            verify_archive(self.result, archive)

    def test_reject_bad_inputs(self):
        loss, hit = fixture()
        for bad in (np.zeros(64), np.ones((64, 256), np.float32), np.ma.masked_all((64, 256)),
                    np.full((64, 256), np.inf), np.full((64, 256), np.nan),
                    np.full((64, 256), -1.e-4)):
            with self.assertRaises(ValueError):
                summarize(dict(loss, native=bad), hit)
        with self.assertRaises(ValueError):
            summarize(loss, dict(hit, edit=hit["edit"].astype(np.uint8)))
        with self.assertRaises(ValueError):
            summarize(loss, dict(hit, extra=hit["calibrated"]))
        del loss["context_alternative"]
        with self.assertRaises(ValueError):
            summarize(loss, hit)


if __name__ == "__main__":
    unittest.main()
