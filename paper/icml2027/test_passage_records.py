"""Independent checks on the public opening-vote and passage results."""

from copy import deepcopy
from decimal import Decimal
from math import nextafter
import re
from unittest import TestCase
from unittest.mock import patch

import passage_records as r
from verify import inventory


def mean(c, name):
    domains = c["levels"][name]["by_domain"]
    return sum(map(Decimal, domains.values())) / len(domains)


def cells(c, name, target, digits):
    gain = mean(c, name) - mean(c, target)
    radius = Decimal(c["critical"]) * Decimal(c["effects"][name]["scale"])
    return (rf"\({gain:+.{digits}f}\) & "
            rf"\([{gain-radius:+.{digits}f},{gain+radius:+.{digits}f}]\)")


class PassageRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def reject(self, path, value, check=r.render):
        d = deepcopy(self.data)
        x = d
        for k in path[:-1]:
            x = x[k]
        self.assertFalse(type(x[path[-1]]) is type(value) and x[path[-1]] == value)
        x[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            check(d)

    def test_generation_and_scope(self):
        text = r.render(self.data)
        self.assertEqual(inventory(text), (2, 16))
        self.assertEqual(text.count(r"\subsection{"), 1)
        self.assertEqual(text.count(r"\label{app:passage}"), 1)
        for name in ("opening-votes", "passage-read"):
            self.assertEqual(text.count(r"\label{tab:" + name + "}"), 1)
            self.assertEqual(text.count(r"\ref{tab:" + name + "}"), 1)
        self.assertNotRegex(re.sub(r"\\(?:label|ref)\{[^}]+\}", "", text),
                            r"[:;]|@[A-Z0-9_]+@|github|/tmp|[0-9a-f]{40}|newcommand|\\cite")
        self.assertNotRegex(r.TEMPLATE.read_text(), r"\d\.\d{4,}")
        flat = " ".join(text.split())
        for phrase in ("two development panels", "4K neural window", "step 11,778, seed 42",
                       "final 256 tokens", "240 histories", "40 concatenated histories",
                       "12,288 or 258,048", "4,096 or 266,240", "within domains 10,000 times",
                       "97.5th percentile", "ten contrasts", "seven contrasts", "0.002",
                       "up to three pairs", "All 20 pairs favored Safe", "after trimming",
                       "Neither panel resolved", "265,985", "beyond 262,144", "unresolved"):
            self.assertIn(phrase, flat)
        r.verify()
        with patch.object(r, "TEX") as artifact:
            artifact.read_bytes.return_value = text.replace("0.0108751", "0.0198751").encode()
            with self.assertRaises(ValueError):
                r.verify()

    def test_tables_from_domain_levels_and_bootstrap_scales(self):
        rows = []
        for study, left, right in (("vote_state", "keep", "safe"), ("vote_state", "pool", "safe"),
                                   ("region_trust", "pool", "region"), ("region_trust", "stripe", "region")):
            line = rf"{left.title()} \(-\) {right.title()}"
            for panel in ("ordinary", "packed"):
                record = self.data[f"{study}/{panel}.json"]
                c = record.get("comparison", record)
                line += " & " + cells(c, "pooled" if left == "pool" else left, right, 6)
            rows.append(line + r" \\")
        for panel, label, count in (("ordinary", "16K", 120), ("packed", "524K", 20)):
            c = self.data[f"passage_read/{panel}.json"]["comparison"]
            for key, name in (("safe", "Safe"), ("rotate", "Rotate"), ("donor", "Donor"),
                              ("recent", "Crop"), ("exchange", "Exchange"), ("flat", "Equal")):
                e = c["effects"][key]
                wins = count - e["worse"] - e["ties"]
                rows.append(rf"{label} & {name} & {cells(c, key, 'read', 7)} & "
                            rf"\({Decimal(e['trimmed']):+.7f}\) & {wins}/{count} \\")
        text = r.render(self.data)
        self.assertEqual([x for x in text.splitlines() if " & " in x and r"\(" in x], rows)
        flat = " ".join(text.split())
        for panel in ("ordinary", "packed"):
            c = self.data[f"passage_read/{panel}.json"]["comparison"]
            self.assertIn(f"{mean(c, 'safe'):.6f} to {mean(c, 'read'):.6f}", flat)
        c = self.data["region_trust/ordinary.json"]["comparison"]
        self.assertIn(f"Safe beat Region by {mean(c, 'region')-mean(c, 'safe'):.6f}", flat)
        p = self.data["passage_read/ordinary.json"]
        parts = p["evidence"]["parts"]
        absent = mean(p["comparison"], "safe") - mean(p["comparison"], "read") - Decimal(
            parts["present"]["contribution"])
        self.assertIn(rf"\({absent:+.6f}\) nats and the rest \({parts['present']['contribution']:+.6f}\)", flat)

    def test_source_pins(self):
        self.assertEqual((len(r.SOURCES), r.SHARED),
                         (11, {"calibrated_cache/result.json", "archive_calibration/result.json"}))
        self.assertTrue(r.SHARED.isdisjoint(r.SOURCES))
        for key in r.pins():
            pins = r.SOURCES if key in r.SOURCES else r.calibration.SOURCES
            with self.subTest(key=key), patch.dict(pins, {key: "0"*64}), self.assertRaises(ValueError):
                r.load()
        self.reject(("passage_read/DESIGN.md",), self.data["passage_read/DESIGN.md"] + "\n")
        # A plausible trim cannot be inferred from the averages alone. Require its original bytes.
        self.reject(("passage_read/ordinary.json", "comparison", "effects", "safe", "trimmed"), .0093)

    def test_same_panels_and_parent_trajectories(self):
        for panel in ("ordinary", "packed"):
            def check(d):
                r.provenance(d, panel)

            vote, region, read = (f"{k}/{panel}.json" for k in r.VERSIONS)
            self.reject((vote, "draws"), 20000, check)
            self.reject((vote, "domains"), ["english"], check)
            self.reject((vote, "targets"), 16384, check)
            self.reject((vote, "levels", "recent", "mean"), 3., check)
            for key in (region, read):
                self.reject((key, "source", "minimum_lag"), 265969, check)
                self.reject((key, "source", "parent"), r.SOURCES[region], check)
                self.reject((key, "comparison", "levels", "safe", "mean"), 3., check)
            self.reject((read, "source", "gap"), 0, check)
            self.reject((region, "source", "groups"), 16, check)
        self.reject((r.VALUE, "parent"), "0"*64, lambda d: r.provenance(d, "packed"))
        self.reject((r.ABSTAIN, "levels", "both_abstain", "mean"), 4., lambda d: r.provenance(d, "packed"))

    def test_bands_signs_and_trimming(self):
        for panel in ("ordinary", "packed"):
            for study in r.VERSIONS:
                prefix = (f"{study}/{panel}.json",) + (() if study == r.VOTE else ("comparison",))

                def check(d):
                    record = d[prefix[0]]
                    r.family(panel, study, record.get("comparison", record))

                self.reject((*prefix, "critical"), 1.96, check)
                self.reject((*prefix, "resample_error"), 1.e-6, check)
                c = self.data[prefix[0]]
                e = c.get("comparison", c)["effects"]["recent"]
                path = (*prefix, "effects", "recent")
                self.reject((*path, "scale"), 0., check)
                self.reject((*path, "band"), e["pointwise"], check)
                self.reject((*path, "better"), 0, check)
                self.reject((*path, "removed"), 2, check)
                self.reject((*path, "trimmed"), e["mean"] + .01, check)
                self.reject((*path, "by_domain", "english"), 0., check)

    def test_registered_decisions_and_boundaries(self):
        for panel in ("ordinary", "packed"):
            for study in r.VERSIONS:
                key = f"{study}/{panel}.json"
                c = self.data[key]
                prefix = (key,) + (() if study == r.VOTE else ("comparison",))
                for name, passed in c.get("comparison", c)["decisions"].items():
                    self.reject((*prefix, "decisions", name), not passed)
        e = deepcopy(self.data["passage_read/ordinary.json"]["comparison"]["effects"])
        e["safe"]["mean"] = .002
        self.assertEqual(r.decisions(r.READ, e), dict(advance=True, association=True,
                                                   distance=True, weighting=False))
        e["safe"]["mean"] = nextafter(.002, 0)
        self.assertFalse(r.decisions(r.READ, e)["advance"])
        e["safe"]["mean"] = .002
        e["exchange"]["trimmed"] = 0.
        self.assertFalse(r.decisions(r.READ, e)["distance"])
        e["donor"]["scale"] = 0.
        self.assertFalse(r.decisions(r.READ, e)["association"])
        e = deepcopy(self.data["vote_state/ordinary.json"]["effects"])
        e["recent"]["trimmed"] = -1.
        self.assertTrue(r.decisions(r.VOTE, e)["history"])
        e["pooled"]["band"][0] = 0.
        self.assertFalse(r.decisions(r.VOTE, e)["trust"])
        e = deepcopy(self.data["region_trust/ordinary.json"]["comparison"]["effects"])
        e["pooled"]["mean"] = .002
        e["recent"]["trimmed"] = 0.
        self.assertEqual(r.decisions(r.REGION, e), dict(location=True, distance=False))

    def test_evidence_and_contributions(self):
        for panel in ("ordinary", "packed"):
            def check(d):
                r.evidence(d, panel, *r.provenance(d, panel))

            region, read = f"region_trust/{panel}.json", f"passage_read/{panel}.json"
            self.reject((region, "evidence", "intact", "work", "stripe", "votes"), 0, check)
            self.reject((read, "evidence", "work", "blocks"), 0, check)
            self.reject((read, "evidence", "maximum", "rotate"), .1, check)
            self.reject((read, "evidence", "parts", "absent", "contribution"), .1, check)
            self.reject((read, "evidence", "parts", "present", "count"), 1, check)
