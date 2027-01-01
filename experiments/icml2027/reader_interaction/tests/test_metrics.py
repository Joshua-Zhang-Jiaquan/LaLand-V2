"""Generated observations. The bootstrap oracle samples document indices directly."""

from copy import deepcopy
import json
import unittest

import numpy as np

from reader_interaction.metrics import compare
from window_gain import ARMS, STRATA, TRIALS, digest, language
from within_width.metrics import compare as within


def generated():
    packets = {}
    for a, arm in enumerate(ARMS):
        p = packets[arm] = dict(split="development", span=65536, retrieve=True)
        for key in ("rows", "constructed", "trials"):
            dest = p[key] = []
            ordinary = key == "rows"
            for d, domain in enumerate(STRATA if ordinary else STRATA[:2]):
                for i in range(64 if ordinary else 20):
                    row = dict(domain=domain, id=i, source=digest([key, d, i]),
                               span=16384 if ordinary else 65536)
                    if key == "trials":
                        state = (i * (a + 1) + d + a) % 7
                        row.update(dict.fromkeys(TRIALS, 0))
                        row.update(latest=int(state < 3), stale=int(state == 4), gap=32768)
                    else:
                        v = (21*i + 7*d + 11*a + 5*i*a) % 20
                        u = (9*i + 13*d + 5*a + 3*i*a + a*d) % 19
                        dummy = dict(first=2., accuracy=.125, first_accuracy=.25)
                        row.update(
                            tokens=256, bytes=500, suffix=digest([d, i]),
                            short=dict(dummy, nll=4 + v / 64),
                            long=dict(dummy, nll=3 + u / 64),
                        )
                    dest.append(row)
    return packets


def direct(columns, n):
    """No frequency weighting, no numerical code from the implementation."""
    rng = np.random.default_rng(42)
    draws = np.zeros((10000, columns.shape[1]))
    for start in range(0, len(columns), n):
        idx = rng.integers(n, size=(10000, n)) + start
        for j in range(columns.shape[1]):
            draws[:, j] += columns[:, j][idx].sum(axis=1)
    draws /= len(columns)
    point = columns.mean(axis=0)
    sd = draws.std(axis=0, ddof=1)
    assert (sd > 0).all()
    maxima = np.abs(draws - point) / sd
    q = np.percentile(maxima.max(axis=1), 95)
    return point, sd, np.percentile(draws, [2.5, 97.5], axis=0).T, q


class Interaction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets = generated()
        cls.results = compare(cls.packets)

    def test_all_joint_intervals(self):
        # Columns are F1, F2, H1, H2. Rows give independent linear contrasts.
        coefs = dict(flat=[-1, 1, 0, 0], hierarchy=[0, 0, -1, 1],
                     architecture=[-.5, -.5, .5, .5], query=[-.5, .5, -.5, .5],
                     interaction=[1, -1, -1, 1])
        measures = {
            "short": lambda r: -r["short"]["nll"],
            "full": lambda r: -r["long"]["nll"],
            "gain": lambda r: r["short"]["nll"] - r["long"]["nll"],
        }
        revision = {"latest": lambda r: r["latest"], "avoid_stale": lambda r: -r["stale"]}
        public = json.dumps(self.results, allow_nan=False)
        self.assertNotIn(self.packets["H2"]["rows"][0]["source"], public)
        self.assertEqual(set(self.results), {"ordinary", "constructed", "revision"})
        for key, panel in (("rows", "ordinary"), ("constructed", "constructed"),
                           ("trials", "revision")):
            result = self.results[panel]
            n, domains = (64, STRATA) if key == "rows" else (20, STRATA[:2])
            funcs = revision if key == "trials" else measures
            self.assertEqual(result["documents"], n * len(domains))
            self.assertEqual(result["outcomes"].keys(), funcs.keys())
            entries = {}
            for name, fn in funcs.items():
                levels = np.array([[fn(r) for r in self.packets[a][key]] for a in ARMS])
                self.assertEqual(result["outcomes"][name].keys(), coefs.keys())
                for k, vec in coefs.items():
                    entries[name, k] = vec @ levels
            x = np.column_stack(tuple(entries.values()))
            point, sd, ci, critical = direct(x, n)
            self.assertAlmostEqual(result["critical"], critical, places=11)
            for j, (name, k) in enumerate(entries):
                cell = result["outcomes"][name][k]
                self.assertAlmostEqual(cell["mean"], point[j])
                self.assertEqual(cell["by_domain"], dict(zip(domains, x[:, j].reshape(-1, n).mean(1))))
                self.assertAlmostEqual(cell["sd"], sd[j], places=12)
                np.testing.assert_allclose(cell["ci95"], ci[j], rtol=0, atol=1e-13)
                band = point[j] + np.array([-1., 1.]) * critical * sd[j]
                np.testing.assert_allclose(cell["simultaneous95"], band, rtol=0, atol=1e-12)

    def test_existing_paired_controls(self):
        old = within(self.packets, self.packets)
        published = language(self.packets, "constructed", 65536)["metrics"]["nll"]
        for label, k in (("F2_vs_F1", "flat"), ("H2_vs_H1", "hierarchy")):
            for outcome, suffix in (("short", "_4k"), ("full", "_full"), ("gain", "_gain")):
                got = self.results["constructed"]["outcomes"][outcome][k]
                ref = published[label + suffix]
                self.assertAlmostEqual(got["mean"], ref["mean"])
                np.testing.assert_allclose(got["ci95"], ref["ci95"], rtol=0, atol=1e-13)
            for outcome, target in (("latest", "latest"), ("avoid_stale", "stale")):
                got = self.results["revision"]["outcomes"][outcome][k]
                ref = old["revision"][target]["contrasts"][label]["end"]
                self.assertEqual(got["mean"], ref["mean"])
                self.assertEqual(got["ci95"], ref["ci95"])

    def test_fixed_domain_offsets(self):
        packets = generated()
        for a, p in enumerate(packets.values()):
            for r in p["trials"]:
                r.update(latest=0, stale=0)
            for r in p["constructed"]:
                r["short"]["nll"] = 5. - a * (1 + STRATA.index(r["domain"])) / 4
        result = compare(packets)
        self.assertEqual(result["revision"]["critical"], 0.)
        panel = result["constructed"]
        self.assertGreater(panel["critical"], 0.)
        contrast = panel["outcomes"]["short"]["flat"]
        self.assertEqual(contrast["by_domain"], dict(english=.25, chinese=.5))
        self.assertEqual(contrast["sd"], 0.)
        self.assertEqual(contrast["ci95"], [.375] * 2)
        self.assertEqual(contrast["simultaneous95"], [.375] * 2)

    def test_invalid_packets(self):
        for bad in (None, {}, {**self.packets, "F3": self.packets["F1"]}):
            with self.assertRaises(ValueError):
                compare(bad)
        for path, value in (
            (("span",), 131072), (("split",), "invalid"), (("rows", 0, "id"), False),
            (("constructed", 0, "tokens"), 256.0), (("constructed", 1, "id"), 0),
            (("trials", 0, "latest"), True), (("trials", 0, "latest"), 2),
            (("trials", 2, "source"), digest("other")),
            (("rows", 0, "short", "nll"), float("nan")),
            (("rows", 0, "long", "nll"), float("inf")),
            (("rows", 0, "short", "nll"), False), (("rows", 1, "long", "nll"), 0.),
        ):
            packets = deepcopy(self.packets)
            ref = packets["H2"]
            for k in path[:-1]:
                ref = ref[k]
            ref[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                compare(packets)
        packets = generated()
        packets["F1"]["trials"][0].update(latest=1, stale=1)
        with self.assertRaises(ValueError):
            compare(packets)
        packets = generated()
        for p in packets.values():
            p["rows"][1]["source"] = p["rows"][0]["source"]
        with self.assertRaises(ValueError):
            compare(packets)
