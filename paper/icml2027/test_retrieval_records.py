"""Recover displayed values and decisions using the public paired aggregates."""

from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from math import log, nextafter
import re
from unittest import TestCase
from unittest.mock import patch

import retrieval_records as r
from verify import inventory


def mean(level):
    x = level.get("domains", level.get("by_domain"))
    return sum(map(Decimal, x.values())) / len(x)


def cells(gain, critical, scale):
    radius = Decimal(critical) * Decimal(scale)
    return rf"\({gain:+.6f}\) & \([{gain-radius:+.6f},{gain+radius:+.6f}]\)"


class RetrievalRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def reject(self, path, value, check=r.render):
        d = deepcopy(self.data)
        item = d
        for key in path[:-1]:
            item = item[key]
        self.assertFalse(type(item[path[-1]]) is type(value) and item[path[-1]] == value)
        item[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            check(d)

    def test_inventory_generation_and_limits(self):
        text = r.render(self.data)
        self.assertEqual(inventory(text), (2, 17))
        self.assertEqual(text.count(r"\subsection{"), 1)
        self.assertEqual(text.count(r"\label{app:retrieval}"), 1)
        for name in ("passage-trust", "passage-overlap"):
            self.assertEqual(text.count(r"\label{tab:" + name + "}"), 1)
            self.assertEqual(text.count(r"\ref{tab:" + name + "}"), 1)
        self.assertNotRegex(re.sub(r"\\(?:label|ref)\{[^}]+\}", "", text),
                            r"[:;]|@[A-Z0-9_]+@|github|/tmp|[0-9a-f]{40}|newcommand|\\cite")
        self.assertNotRegex(r.TEMPLATE.read_text(), r"\d\.\d{4,}")
        flat = " ".join(text.split())
        for phrase in ("step 11,778", "4K neural", "120 ordinary and 20 packed", "12 contrasts",
                       "10,000 draws", "97.5th percentile", "Prior beat Guard on both panels",
                       "Both lower limits fell short", "beyond 262,144", "19 pairs",
                       "64 shifted 16K histories", "different target positions", "17 effects",
                       "20,000 draws", "intervals spanning zero", "still above RA alone",
                       "do not measure latency"):
            self.assertIn(phrase, flat)
        r.verify()
        with patch.object(r, "TEX") as artifact:
            artifact.read_bytes.return_value = text.replace("0.009191", "0.090191").encode()
            with self.assertRaises(ValueError):
                r.verify()

    def test_guard_table_from_domain_levels(self):
        expected = []
        for name, k in (("Safe", "safe"), ("Rotate", "rotate"), ("Donor", "donor"),
                        ("Crop", "recent"), ("Exchange", "exchange"), ("Score", "read"),
                        ("Equal", "flat"), ("First 41", "prefix"), ("Prior", "prior")):
            line = name
            for p in ("ordinary", "packed"):
                s = self.data[f"passage_trust/{p}.json"]["comparison"]
                old = self.data[f"passage_read/{p}.json"]["comparison"]["levels"]
                # The new rotate and donor arms can stop. Only the reference levels match.
                left = old[k] if k in ("safe", "read", "flat", "recent") else s["levels"][k]
                gain = mean(left) - mean(s["levels"]["guard"])
                line += " & " + cells(gain, s["critical"], s["effects"][k]["scale"])
            expected.append(line + r" \\")
        rows = [x for x in r.render(self.data).splitlines() if " & " in x and r"\(" in x]
        self.assertEqual(rows[:9], expected)

    def test_overlap_table_and_interactions_from_frozen_levels(self):
        old = self.data[r.CROSSED]["outcomes"]["mid"]["losses"]
        s = self.data[r.OVERLAP]["comparison"]
        earlier = {v["path"]: mean(v) for v in old}
        levels = {(x["anchor"], x["arm"]): mean(x) for x in s["losses"]}
        effects = {(x["anchor"], x["left"], x["right"]): x for x in s["effects"]}
        expected, gains = [], {}
        labels = {"C4_16": "Copy", "RL": "RL", "RA": "RA"}

        def tail(key, gain):
            e = effects[key]
            return cells(gain, s["critical"], e["sd"]) + rf" & {64-e['ties']-e['losses']} \\"

        for arm, label in (("base", "Base"), ("bag", "Counts")):
            for base, title in labels.items():
                left = earlier[base] if arm == "base" else levels[base, arm]
                right = levels[base, "select"]
                gains[base] = earlier[base] - right
                expected.append(f"{title}, {label} & {left:.6f} & {right:.6f} & "
                                + tail((base, arm, "select"), left - right))
        for a, b in (("C4_16", "RL"), ("RL", "RA")):
            x, y = gains[a], gains[b]
            expected.append(rf"{labels[a]} \(-\) {labels[b]} & \({x:+.6f}\) & \({y:+.6f}\) & "
                            + tail(("difference", a, b), x - y))
        text = r.render(self.data)
        self.assertEqual([x for x in text.splitlines() if " & " in x and r"\(" in x][9:], expected)
        self.assertIn(f'recovered {levels["RA","select"]-levels["RA","stop"]:.6f} nats', text)
        self.assertIn(f'leaving loss at {levels["RA","stop"]:.6f}', text)

    def test_work_and_prefix_bound(self):
        text = " ".join(r.render(self.data).split())
        rates = [Fraction(1, k) for k in (128, 32, 8)]
        for n in range(1, 43):
            miss = sum((1-x)**n for x in rates)
            self.assertEqual(1/(1+miss) <= Fraction(1, 2), n <= 41)
        self.assertEqual(r.CUTOFF, 41)
        self.assertIn(f"{log(2)/256:.6f} nats per token", text)
        self.assertIn(r"w_0\leq\sum_{r>0}w_r(1-r)", text)
        for p, size in (("ordinary", 240), ("packed", 40)):
            e = self.data[f"passage_trust/{p}.json"]["evidence"]
            work = e["work"]
            queries = sum(x["reads"] for x in e["parts"].values())
            self.assertIn(f'{work["guard"]["stopped"]} of {size} suffixes and made '
                          f'{queries:,} of {size*256:,} lookups', text)
            self.assertEqual(work["guard"]["value_tokens"], queries * 4 * 128)
            self.assertLess(work["guard"]["value_tokens"] / work["prior"]["value_tokens"], .75)
            self.assertLess(e["checks"]["guard"]["peak"], log(2))
        work = self.data[r.OVERLAP]["comparison"]["work"]
        self.assertIn(rf'{100*(1-work["stops"]["RA"]["blocks"]/work["blocks"]):.2f}\%', text)

    def test_pins_and_stored_values(self):
        self.assertEqual(len(r.SOURCES), 5)
        self.assertEqual(r.SHARED, {"crossed_history/result.json"} | {
            f"{k}/{p}.json" for k in ("vote_state", "passage_read") for p in ("ordinary", "packed")})
        self.assertTrue(r.SHARED.isdisjoint(r.SOURCES))
        for pins in (r.SOURCES, r.SHARED_PINS):
            for k in pins:
                with self.subTest(key=k), patch.dict(pins, {k: "0"*64}), self.assertRaises(ValueError):
                    r.load()
        self.reject((r.TRUST,), self.data[r.TRUST] + "\n")
        # A plausible but different sensitivity estimate still changes the aggregate.
        self.reject(("passage_trust/ordinary.json", "comparison", "effects", "safe", "trimmed"), .0077)

    def test_guard_pairing_intervals_and_bounds(self):
        for p in ("ordinary", "packed"):
            def check(d):
                r.guard(d, p)

            k = f"passage_trust/{p}.json"
            for path, value in (
                (("source", "parent"), "f"*64), (("source", "draws"), 20000),
                (("source", "pairs"), 64), (("source", "minimum_lag"), 265969),
                (("comparison", "levels", "flat", "mean"), 4.),
                (("comparison", "critical"), 1.96),
                (("comparison", "effects", "prior", "removed"), 0),
                (("comparison", "effects", "read", "band"),
                 self.data[k]["comparison"]["effects"]["read"]["pointwise"]),
                (("comparison", "effects", "safe", "ties"), 4),
                (("comparison", "effects", "exchange", "trimmed"), .5),
                (("evidence", "work", "guard", "reads"), 0),
                (("evidence", "work", "prefix", "reads"), 42),
                (("evidence", "work", "prior", "value_tokens"), 42),
                (("evidence", "work", "donor", "votes"), 0),
                (("evidence", "checks", "guard", "peak"), log(2)+1.e-6),
                (("evidence", "checks", "prior", "maximum"), 1.e-6),
                (("evidence", "index_bytes"), 0), (("evidence", "efficient"), False),
                (("evidence", "parts", "present", "contribution"), 0.),
            ):
                self.reject((k, *path), value, check)
            self.reject((f"vote_state/{p}.json", "levels", "exchange_safe", "by_domain", "english"),
                        0., check)
            for name, value in self.data[k]["comparison"]["decisions"].items():
                self.reject((k, "comparison", "decisions", name), not value, check)

    def test_overlap_cut_controls_and_interactions(self):
        s = self.data[r.OVERLAP]["comparison"]
        for path, value in (
            (("source", "parent"), r.SHARED_PINS["passage_read/ordinary.json"]),
            (("source", "history"), 524288), (("source", "neural"), 16384),
            (("witness", "replayed"), 71), (("witness", "linked_targets"), "f"*64),
            (("comparison", "draws"), 10000), (("comparison", "critical"), 1.96),
            (("comparison", "count_error"), .01), (("comparison", "groups", "RL", "far", "targets"), 0),
            (("comparison", "numeric", "C4_16/stop", "peak"), 1.),
            (("comparison", "work", "prefixes"), 7), (("comparison", "work", "blocks"), 1),
            (("comparison", "work", "stops", "RA", "reads"), 100),
            (("comparison", "effects", 15, "mean"), -.01),
            (("comparison", "effects", 16, "domains", "math"), 0.),
            (("comparison", "effects", 16, "simultaneous"), s["effects"][16]["pointwise"]),
        ):
            self.reject((r.OVERLAP, *path), value, r.overlap)
        prior = self.data[r.CROSSED]["outcomes"]["mid"]["losses"]
        for base, checks in s["decisions"].items():
            i = next(i for i, row in enumerate(prior) if row["path"] == base)
            self.reject((r.CROSSED, "outcomes", "mid", "losses", i, "mean"), 3., r.overlap)
            for k, value in checks.items():
                self.reject((r.OVERLAP, "comparison", "decisions", base, k), not value, r.overlap)

    def test_unrounded_decision_boundaries(self):
        e = {k: dict(scale=1., mean=.002, band=[.001, .003], trimmed=.001) for k in r.CONTROLS}
        self.assertTrue(r.guard_decisions(e)["advance"])
        for k in ("flat", "read"):
            for field in ("band", "trimmed"):
                values = deepcopy(e)
                values[k][field] = [-.002, .003] if field == "band" else -.002
                self.assertFalse(r.guard_decisions(values)["retain"])
        e["donor"]["trimmed"] = 0.
        e["recent"]["scale"] = 0.
        self.assertFalse(r.guard_decisions(e)["association"])
        self.assertFalse(r.guard_decisions(e)["distance"])
        rows = [dict(mean=.002, simultaneous=[.001, .003], descriptive=False) for _ in range(5)]
        self.assertTrue(r.overlap_decisions(rows, 12288)["stopped"])
        self.assertFalse(r.overlap_decisions(rows, 12289)["work"])
        rows[-1]["simultaneous"][0] = -.002
        self.assertFalse(r.overlap_decisions(rows, 12288)["retention"])
        rows[0]["mean"] = nextafter(.002, 0.)
        self.assertFalse(r.overlap_decisions(rows, 12288)["selection"])
        rows[0]["simultaneous"][1] = nextafter(.002, 0.)
        self.assertTrue(r.overlap_decisions(rows, 12288)["excluded"])
        rows[0]["descriptive"] = True
        self.assertFalse(r.overlap_decisions(rows, 12288)["excluded"])
