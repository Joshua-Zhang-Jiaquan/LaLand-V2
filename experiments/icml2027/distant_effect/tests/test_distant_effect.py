"""Generated scores only, with a separate direct resampling calculation."""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from math import fsum, log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from distant_effect import aggregate, report, verify
from distant_effect.__main__ import main, read
from distant_effect.check import MODES, PINS, PRIMARY

META = {k: sha256(k.encode()).hexdigest() for k in PINS}


def side(number):
    p = np.arange(256, dtype=np.float64)
    length = (p + number) % 5
    hits = np.where((length > 0) & (p % 3 == 1), 1 + p % 4, 0.)
    recent = 5. + p/1000 + number/1000
    active = length > 0
    change = np.where(hits > 0, -.02 - .0004*number, active * .0005)
    return dict(native=recent+.02, recent=recent, full=recent-.001 - number*.00001,
                exchanged=recent+.003, remote=recent+change, swapped=recent-.00001*number,
                fixed=recent+.5*change, length=length, hits=hits)


def sample():
    return [("zh" if i == 0 else "math", side(2*i), side(2*i+1)) for i in range(20)]


class Inference(TestCase):
    def test_bootstrap_against_independent_pair_weights(self):
        panel = sample()
        for _, a, b in panel:
            for x in (*a.values(), *b.values()):
                x.flags.writeable = False
        s = aggregate(panel, META)
        self.assertIs(verify(s, META), s)
        rng = np.random.default_rng(42)
        indices = rng.integers(0, 20, 200000).reshape(10000, 20)
        weights = np.stack([(indices == i).sum(axis=1) for i in range(20)], axis=1)
        bounds = []
        for k, control in zip(PRIMARY, ("recent", "swapped", "full"), strict=True):
            pair = [fsum(u-v for x in (a, b) for u, v in zip(x[control], x["remote"])) / 512
                    for _, a, b in panel]
            self.assertAlmostEqual(s["effects"][k]["mean"], fsum(pair)/20)
            self.assertAlmostEqual(s["effects"][k]["trimmed"], fsum(sorted(pair)[:-3])/17)
            self.assertEqual(s["effects"][k]["positive"], 20)
            self.assertEqual(s["effects"][k]["excluded"], 3)
            bounds.append(np.abs((weights @ pair) / 20 - fsum(pair)/20))
        radius = np.percentile(np.maximum.reduce(bounds), 95.)
        self.assertAlmostEqual(s["simultaneous"]["radius"], radius, places=14)
        self.assertGreater(radius, 0.)
        self.assertTrue(s["simultaneous"]["passed"])
        for k in PRIMARY:
            effect = s["effects"][k]
            self.assertAlmostEqual(effect["band95"][0], effect["mean"] - radius)
            self.assertAlmostEqual(effect["band95"][1], effect["mean"] + radius)
        self.assertEqual(s["domains"]["zh"]["targets"], 512)
        reverse = aggregate([(d, b, a) for d, a, b in panel], META)
        self.assertAlmostEqual(reverse["simultaneous"]["radius"], radius, places=14)
        for key in PRIMARY:
            self.assertAlmostEqual(s["effects"][key]["mean"], reverse["effects"][key]["mean"])
            self.assertEqual(s["effects"][key]["positive"], reverse["effects"][key]["positive"])

    def test_trim_only_favorable_pairs(self):
        panel = sample()
        for i, (_, a, b) in enumerate(panel):
            for x in (a, b):
                x["full"][:] = x["remote"] + (.5 if i == 0 else -.125 if i == 1 else 0.)
        stats = aggregate(panel, META)["effects"]["full_minus_remote"]
        self.assertEqual((stats["positive"], stats["tied"], stats["negative"]), (1, 18, 1))
        self.assertEqual(stats["excluded"], 1)
        self.assertAlmostEqual(stats["trimmed"], -.125/19)
        self.assertGreater(stats["mean"], 0.)

    def test_coverage_and_contributions(self):
        panel = sample()
        s = aggregate(panel, META)
        counts = s["coverage"]
        total = 0
        for k in range(5):
            cell = counts["by_length"][str(k)]
            values = [(x["recent"][j]-x["remote"][j], x["hits"][j]) for _, a, b in panel
                      for x in (a, b) for j in range(256) if x["length"][j] == k]
            self.assertEqual(cell["targets"], len(values))
            self.assertEqual(cell["direct"], sum(z > 0 for _, z in values))
            self.assertEqual(cell["target_votes"], sum(z for _, z in values))
            combined = fsum(z for z, _ in values)
            self.assertAlmostEqual(cell["contribution"][PRIMARY[0]], combined/10240)
            self.assertAlmostEqual(cell["conditional"][PRIMARY[0]], combined/len(values))
            total += len(values)
        self.assertEqual(total, 10240)
        opportunities = counts["support"]
        self.assertGreater(opportunities["direct"]["conditional"][PRIMARY[0]], 0)
        self.assertLess(opportunities["missed"]["conditional"][PRIMARY[0]], 0)
        self.assertEqual(opportunities["direct"]["targets"] + opportunities["no_direct"]["targets"], total)

    def test_single_zero_lower_bound_blocks_success(self):
        panel = sample()
        for _, a, b in panel:
            for x in (a,b):
                for k in MODES:
                    x[k][:] = 4.
                x["length"][:] = 4
                x["hits"][:] = 1
                x["remote"][:] = x["full"][:] = 3.875
        s = aggregate(panel, META)
        self.assertEqual(s["simultaneous"]["radius"], 0.)
        self.assertFalse(s["simultaneous"]["passed"])
        self.assertEqual(s["effects"]["full_minus_remote"]["tied"], 20)
        self.assertEqual(s["effects"]["full_minus_remote"]["band95"][0], 0.)
        self.assertIsNone(s["coverage"]["by_length"]["0"]["conditional"])
        self.assertEqual(s["coverage"]["support"]["missed"]["targets"], 0)

    def test_prefix_each_side_and_no_match_controls(self):
        for k in ("remote", "swapped"):
            panel = sample()
            first, second = panel[0][1:]
            first[k][1] -= 2
            second[k][0] = second["recent"][0] + log(2.)
            second[k][1] -= 1.
            self.assertAlmostEqual(aggregate(panel, META)["bounds"]["max_prefix_excess"][k], log(2.))
            second[k][0] += 5e-10
            with self.assertRaisesRegex(ValueError, "prefix"):
                aggregate(panel, META)
        for k in ("fixed", "remote"):
            panel = sample()
            panel[0][1][k][0] += 1e-8
            with self.assertRaisesRegex(ValueError, "inactive"):
                aggregate(panel, META)

    def test_reject_incomplete_panels(self):
        panel = sample()
        for rows in ([], panel[:-1], panel + panel[:1], panel[::-1], [("qa", {}, {})] + panel[1:]):
            with self.assertRaises(ValueError):
                aggregate(rows, META)
        for key, value in (("hits", np.ones(256)), ("hits", np.full(256, 1.1)),
                           ("length", np.full(256, 5.)), ("length", np.ones(256, np.int64)),
                           ("full", np.zeros(256, np.float32)), ("native", np.ones((256,1))),
                           ("swapped", np.full(256, float("nan"))), ("full", np.full(256, -1.)),
                           ("remote", np.full(256, float("inf"))), ("extra", np.zeros(256))):
            with patch.dict(panel[0][1], {key: value}), self.assertRaises(ValueError):
                aggregate(panel, META)
        for pins in ({}, dict(META, source="f"), dict(META, source="A"*64), dict(META, new="0"*64)):
            with self.assertRaises(ValueError):
                aggregate(panel, pins)

    def test_public_mutations_and_cli(self):
        s = aggregate(sample(), META)
        raw = json.dumps(s, sort_keys=True, allow_nan=False).encode()
        self.assertEqual(verify(json.loads(raw)), s)
        with self.assertRaises(ValueError):
            verify(s, dict(META, parent="0"*64))
        for name, value in (("simultaneous.passed", False), ("simultaneous.radius", 0.),
                            ("simultaneous.stratified", True), ("simultaneous.bracket", [0.,0.]),
                            ("bounds.max_prefix_excess.remote", .75), ("metadata.source", "raw"),
                            ("domains.zh.pairs", 2), ("domains.math.means.native", 9.),
                            ("effects.recent_minus_remote.excluded", 2),
                            ("effects.fixed_minus_remote.band95", [0.,1.]),
                            ("coverage.support.direct.direct", 0),
                            ("coverage.support.active.contribution.recent_minus_remote", 1.),
                            ("coverage.by_length.1.targets", 100)):
            bad = deepcopy(s)
            field, *route = name.split(".")[::-1]
            point = bad
            for k in route[::-1]:
                point = point[k]
            point[field] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify(bad)
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            p = Path(temp)/"mock.json"
            p.write_bytes(raw)
            h = sha256(raw).hexdigest()
            text = StringIO()
            with patch("sys.argv", ["distant_effect", "--result", str(p), "--sha256", h]), redirect_stdout(text):
                main()
            self.assertTrue(text.getvalue().startswith(report(s)))
            self.assertIn(h, text.getvalue())
            self.assertNotIn(META["capture"], text.getvalue())
            with self.assertRaises(ValueError):
                read(p, "f"*64)
            p.write_bytes(b'{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                read(p, sha256(p.read_bytes()).hexdigest())
