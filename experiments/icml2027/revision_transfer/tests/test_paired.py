import copy
import unittest

import numpy as np
from revision_transfer import ARMS, LANGUAGES, paired, summarize


def fake():
    trials = []
    studies = []
    for d in LANGUAGES:
        for i in range(20):
            trials.append(
                dict(
                    domain=d,
                    id=i,
                    source=str(i),
                    gap=1,
                    latest=0,
                    stale=1,
                    exact=1,
                    removed=0,
                    unrelated=1,
                    hit=1,
                )
            )
        for i in range(23, 36, 4):
            rows = [
                dict(
                    query=q,
                    tokens=4,
                    pages=1,
                    selected=1,
                    stale_page=1,
                    shortlist=1,
                    region=1,
                    learned=dict(exact=0, stale=1),
                )
                for q in range(16)
            ]
            studies.append(
                dict(domain=d, id=i, fingerprint=str(i), task="update", answers=rows)
            )
    return dict(trials=trials, linked=dict(records=studies))


class TestRevision(unittest.TestCase):
    def test_matching_and_coverage(self):
        x = {k: fake() for k in ARMS}
        meta = {k: dict(update_hours=10, nll_16k=3, nll_4k=3.5) for k in ARMS}
        row = x["H1"]["linked"]["records"][1]["answers"][3]
        row["learned"].update(exact=1, stale=0)
        out = summarize(x, meta)
        self.assertEqual(out["support"]["both"], 128)
        self.assertEqual(out["by_support"]["both"]["H1"]["stale"], 127)
        stats = out["linked"]["effects"]["H1_vs_F2"]
        self.assertEqual(stats["stale_reduction"]["better"], 1)
        self.assertEqual(stats["latest_gain"]["gain"], 1 / 128)
        self.assertEqual(stats["latest_gain"]["interval"][0], 0)
        for key, val in (
            ("stale_page", 0),
            ("selected", 0),
            ("query", 10),
            ("tokens", 3),
        ):
            with self.subTest(key=key):
                z = copy.deepcopy(x)
                z["H1"]["linked"]["records"][1]["answers"][3][key] = val
                with self.assertRaises(ValueError):
                    summarize(z, meta)
        row["learned"]["stale"] = 1
        with self.assertRaises(ValueError):
            summarize(x, meta)

    def test_bootstrap_groups_within_language(self):
        x = np.zeros((2, 4, 16, 2), dtype=np.uint8)
        y = np.zeros_like(x)
        x[0, :, :, 0] = 1
        y[0, :, :, 1] = 1
        result = paired(x, y)
        self.assertEqual(result["latest_gain"]["interval"], [0.5, 0.5])
        self.assertEqual(result["stale_reduction"]["interval"], [0.5, 0.5])
        self.assertEqual(paired(y, x)["stale_reduction"]["interval"], [-0.5, -0.5])
        x[0, 1:, :, 0] = 0
        self.assertEqual(paired(x, y)["latest_gain"]["interval"][0], 0)

    def test_identity(self):
        x = {k: fake() for k in ARMS}
        meta = {k: dict(update_hours=10, nll_16k=3, nll_4k=3.5) for k in ARMS}
        for key in ("source", "id", "domain"):
            z = copy.deepcopy(x)
            z["F2"]["trials"][0][key] = "different"
            with self.assertRaises(ValueError):
                summarize(z, meta)
        with self.assertRaises(ValueError):
            summarize({}, meta)
