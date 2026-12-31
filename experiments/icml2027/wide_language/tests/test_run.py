from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wide_effect.tests.test_summary import panels
from wide_language import run, join, table
from window_gain import cases, digest


def fixture(step=11008, group="flat"):
    arms = run.COHORT[group]
    a, b = panels(arms)

    def bind(rows, n):
        packet = {}
        for arm, v in rows.items():
            s = dict(
                step=n,
                arm=arm,
                size=7,
                positions=run.b.positions(n),
                nll=sum(x["long"]["nll"] for x in v) / 256,
            )
            s.update(
                {key: digest([n, arm, key]) for key in ("sidecar", "sha256", "dev")}
            )
            packet[arm] = (s, digest(n), dict(rows=v))
        return packet

    return bind(a, step), bind(b, run.ANCHORS[step]), cases(a[arms[0]], "rows", 16384)


class TestWide(unittest.TestCase):
    def test_pair_and_full(self):
        for step, group in (
            (11008, "flat"),
            (11394, "all"),
            (11650, "hierarchy"),
            (11778, "all"),
        ):
            x, y, p = fixture(step, group)
            with patch.object(run, "CASES", p):
                v = run.combine(x, y, step)
            self.assertEqual(v["current"]["positions"], run.b.positions(step))
            self.assertEqual(v["results"]["arms"], list(x))
            self.assertEqual(
                v["results"]["progression_checked"], 18 if group == "all" else 0
            )

    def test_reject_swaps_unequal_data_reused_and_inconsistent(self):
        for field, value in (
            ("arm", "H2"),
            ("step", 11002),
            ("nll", 10),
            ("positions", 1),
            ("size", 0),
            ("sha256", "A"),
            ("dev", False),
            ("sidecar", 0),
        ):
            x, y, p = fixture()
            x["F1"][0][field] = value
            with patch.object(run, "CASES", p), self.assertRaises(ValueError):
                run.combine(x, y, 11008)
        x, y, p = fixture()
        x["F2"][0]["sha256"] = y["F1"][0]["sha256"]
        with self.assertRaises(ValueError):
            run.combine(x, y, 11008)
        x, y, p = fixture()
        x["F2"] = (x["F2"][0], digest(75), x["F2"][2])
        with self.assertRaises(ValueError):
            run.combine(x, y, 11008)
        x, y, p = fixture()
        with self.assertRaises(ValueError):
            run.combine(dict(reversed(x.items())), y, 11008)
        with self.assertRaises(ValueError):
            run.combine(x, y, 11008)

    def test_missing_or_incorrect_archival_request(self):
        for n, g, prior, pin in (
            (True, "flat", None, None),
            (11008, "unknown", None, None),
            (11008, "flat", "a", None),
            (11002, "all", "a", "3" * 64),
            (11008, "flat", None, "0" * 64),
            (11008, "flat", "a", "3" * 65),
        ):
            with self.assertRaises(ValueError):
                run.run(Path("."), n, g, prior, pin)

    def test_first_observations(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            x, y, p = fixture()
            files = []
            for a, entry in x.items():
                f = d / a
                f.write_text(json.dumps(entry[0]))
                files.append((f, run.sha(f)))

            def inputs(root, a, n, b, prior=None):
                if n == 11008:
                    self.assertEqual(prior, x[a][0])
                return x[a] if n == 11008 else y[a]

            with (
                patch.object(join, "receipt", side_effect=inputs),
                patch.object(join, "verified_boundaries", return_value={}),
                patch.object(run, "CASES", p),
            ):
                out = join.join(d, 11008, "flat", files)
                self.assertEqual(
                    out["current"]["observations"], [row[0] for row in x.values()]
                )
                for wrong in (
                    files[:1],
                    files[::-1],
                    [(files[0][0], "8" * 64), files[1]],
                ):
                    with self.assertRaises(ValueError):
                        join.join(d, 11008, "flat", wrong)

    def test_render_rejects_corrupt_evidence(self):
        packets = table.inventory()
        r = packets[11008, "flat"]
        b = run.verified_boundaries()
        for key in ("F2_vs_F1", "F1_context", "F2_vs_F1_change", "F1_since_profile"):
            bad = deepcopy(r)
            for cell in bad["results"]["effects"].values():
                cell[key]["mean"] += 0.05
                for d in cell[key]["by_domain"]:
                    cell[key]["by_domain"][d] += 0.05
            with self.assertRaises(ValueError):
                table.check(bad, 11008, "flat", b)
        bad = deepcopy(r)
        bad["anchor"]["observations"][0]["dev"] = "0" * 64
        with self.assertRaises(ValueError):
            table.check(bad, 11008, "flat", b)
        bad = deepcopy(r)
        bad["results"]["effects"]["first"]["F2_vs_F1"]["ci95"] = [1, -1]
        with self.assertRaises(ValueError):
            table.check(bad, 11008, "flat", b)
