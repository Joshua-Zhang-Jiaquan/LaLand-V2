"""Independent checks on the public equations, captions, and displayed cells."""

from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import re
from unittest import TestCase
from unittest.mock import patch

import streaming_records as s
from verify import inventory


def mean(record):
    return sum(Decimal(v) for v in record["domains"].values()) / 4


class StreamingRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = s.load()
        cls.text = s.render(cls.data)

    def reject(self, path, value, check=s.render):
        d = deepcopy(self.data)
        entry = d
        for k in path[:-1]:
            entry = entry[k]
        self.assertNotEqual(entry[path[-1]], value)
        entry[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            check(d)

    def test_anonymous_insert(self):
        s.verify()
        self.assertEqual(inventory(self.text), (2, 15))
        self.assertEqual(len(s.SOURCES), 12)
        self.assertEqual(len(s.SHARED), 5)
        self.assertTrue(set(s.SOURCES).isdisjoint(s.ridge.SOURCES))
        self.assertTrue(s.SHARED <= set(s.ridge.SOURCES))
        self.assertEqual(re.findall(r"\\label\{([^}]+)\}", self.text),
                         ["app:streaming", "tab:streaming-time", "tab:streaming-loss"])
        self.assertNotRegex(re.sub(r"\\(?:label|ref)\{[^}]+\}", "", self.text),
                            r"[:;]|@[A-Z0-9_]+@|github|/tmp|[a-f0-9]{40}|newcommand")
        self.assertEqual(self.text.encode(), s.TEX.read_bytes())

    def test_source_bytes_and_lineage(self):
        for key, sha in s.pins().items():
            self.assertEqual(sha256((s.BASE / key).read_bytes()).hexdigest(), sha)
        with patch.dict(s.SOURCES, {s.INV: "a" * 64}), self.assertRaises(ValueError):
            s.load()
        self.reject((s.INV, "binding", "archive"), "a" * 64, s.provenance)
        self.reject((s.TIME, "binding", "history"), "b" * 64, s.provenance)
        self.reject((s.ERROR, "linked_targets"), "b" * 64, s.provenance)
        self.reject((s.STUDENT, "panel_digest"), "c" * 64, s.provenance)
        self.reject((s.FIT[s.ERROR], "modes", "L", "rank"), 55, s.provenance)
        self.reject((s.FIT[s.STUDENT], "details", "M", "alpha"), 1., s.provenance)
        self.reject((s.VAL[s.STUDENT], "source", "documents"), 64, s.provenance)
        self.reject((s.VAL[s.ERROR], "binding", "order"), "x", s.provenance)
        self.reject((s.FIT[s.ERROR], "modes", "L", "gradient"), 0.)  # Unprinted field still pinned.

    def test_all_loss_contrasts_from_domain_means(self):
        panels = self.text.split(r"\midrule")
        rows = panels[2].split(r"\bottomrule")[0].strip().splitlines()
        # Use the independent registered ordering, including the two distinct arms named M.
        ids = [(s.INV, j) for j in (4, 2, 3)] + [(s.ERROR, j) for j in (7, 0, 2, 5, 6)]
        ids += [(s.STUDENT, j) for j in (0, 2, 7)]
        for line, (key, j) in zip(rows, ids, strict=True):
            record = self.data[key]["comparison"]
            effect = record["effects"][j]
            levels = {r["path"]: r for r in record["losses"]}
            left, right = levels[effect["left"]], levels[effect["right"]]
            change = mean(left) - mean(right)
            radius = Decimal(record["critical"]) * Decimal(effect["sd"])
            places = 9 if key == s.INV else 6
            self.assertIn(rf"\({change:+.{places}f}\)", line)
            self.assertIn(rf"\([{change-radius:.{places}f},{change+radius:.{places}f}]\)", line)
            fixed, lost = (sum(d[event] for d in effect["by_domain"].values())
                           for event in ("fixed", "broken"))
            self.assertTrue(line.endswith(f"& {fixed} & {lost}" + r" \\"))
            self.assertEqual(fixed - lost, right["correct"] - left["correct"])
        self.assertIn(r"Scalar \(-\) vector & \(-0.000295\)", rows[5])
        self.assertIn(r"Hard labels \(-\) student & \(-0.000373\)", rows[8])

    def test_clock_cells_and_paired_ratios(self):
        score = self.data[s.TIME]["clocks"]["clocks"]["cpu"]["score"]
        quality = self.data[s.INV]["comparison"]["losses"]
        for arm in ("E", "C2", "I0", "I1"):
            loss = mean(next(r for r in quality if r["path"] == arm))
            ms = Decimal(score["paths"][arm]["median_ns"]) / 10**6
            line = next(x for x in self.text.splitlines() if x.startswith(arm + " & "))
            self.assertIn(f"{arm} & {loss:.9f} & {ms:.3f}", line)
            if arm == "E":
                continue
            r = score["ratios"][arm + "/E"]
            self.assertIn(f"{r['median']:.6f}", line)
            self.assertNotIn(f"{ms / (Decimal(score['paths']['E']['median_ns']) / 10**6):.6f}", line)
            self.assertTrue(line.endswith(r" & 64/64 \\"))
            self.assertIn(rf"\([{r['ci95'][0]:.6f},{r['ci95'][1]:.6f}]\)", line)

    def test_scope_and_decisions(self):
        flat = " ".join(self.text.split())
        for phrase in ("11,778 and seed 42", "16,384 targets", r"1.129305\% to 0.013945\%",
                       "I0 had slightly lower loss", "median process CPU time through scoring",
                       "eight calls per solver", "excludes F2, key projection, candidate search",
                       "Full generation cost remains open", "Memory started empty",
                       "11,174,412 and 981,516", "12 correct predictions over E",
                       "interval included zero after refitting", "7,586 correct predictions",
                       "192 training histories", "48 for training validation", "20,000 bootstrap"):
            self.assertIn(phrase, flat)
        for key, check in ((s.ERROR, "pairing"), (s.INV, "correction"), (s.STUDENT, "over_S")):
            self.reject((key, "comparison", "checks", check), True)
        self.reject((s.ERROR, "work", "storage", "M"), 981516)
        self.reject((s.ERROR, "comparison", "effects", 2, "fixed"), 51)
        self.reject((s.STUDENT, "comparison", "effects", 0, "simultaneous"),
                    self.data[s.STUDENT]["comparison"]["effects"][0]["pointwise"])
        self.reject((s.INV, "verification", "I1", "relative"), .002)

    def test_clock_scope_tamper(self):
        self.reject((s.TIME, "binding", "threads"), 2, s.timing)
        self.reject((s.TIME, "binding", "units"), "ms", s.timing)
        self.reject((s.TIME, "clocks", "primary"), "cpu/trace/I1/E", s.timing)
        self.reject((s.TIME, "clocks", "repetitions"), 6, s.timing)
        self.reject((s.TIME, "clocks", "clocks", "cpu", "score", "ratios", "I1/E", "faster"),
                    45, s.timing)
        self.reject((s.TIME, "clocks", "clocks", "cpu", "score"),
                    self.data[s.TIME]["clocks"]["clocks"]["wall"]["score"])
