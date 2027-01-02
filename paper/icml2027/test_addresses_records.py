"""Check the anonymous address tables using only the released aggregates."""

from copy import deepcopy
from decimal import Decimal
import re
from unittest import TestCase
from unittest.mock import patch

import addresses_records as r
from verify import inventory


class AddressRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def reject(self, path, value, check=r.render):
        changed = deepcopy(self.data)
        node = changed
        for token in path[:-1]:
            node = node[token]
        self.assertFalse(type(node[path[-1]]) is type(value) and node[path[-1]] == value)
        node[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            check(changed)

    def test_inventory_generation_and_anonymity(self):
        text = r.render(self.data)
        self.assertEqual(inventory(text), (2, 13))
        self.assertEqual(text.count(r"\subsection{"), 1)
        self.assertEqual(text.count(r"\label{app:addresses}"), 1)
        for name in ("address-rates", "prompt-bits"):
            self.assertEqual(text.count(r"\label{tab:" + name + "}"), 1)
            self.assertEqual(text.count(r"\ref{tab:" + name + "}"), 1)
        self.assertNotRegex(re.sub(r"\\(?:label|ref)\{[^}]+\}", "", text),
                            r"[:;]|@[A-Z0-9_]+@|github|/tmp|[0-9a-f]{40}|newcommand|\\cite")
        flat = " ".join(text.split())
        for phrase in ("64 development histories", "11,778", "seed 42", "4K neural window",
                       "16K lexical history", "final 256 tokens", "20,000 paired bootstrap",
                       "separately for each study", "six of 13 paired", "nine substitution",
                       "eight contrasts", "192 histories for fitting and 48 for validation",
                       "16K neural traces", "separate 4K neural traces", "fitted six weights",
                       "six lexical features", "6,144 positions", "16 places", "0.005",
                       "0.010", "0.020 tolerance", "required \\(-0.020\\)",
                       "0.006472 excluded", "lexical refit won", "qualified for timing"):
            self.assertIn(phrase, flat)
        r.verify()
        with patch.object(r, "TEX") as artifact:
            artifact.read_bytes.return_value = text.replace("0.006472", "0.010000").encode()
            with self.assertRaises(ValueError):
                r.verify()

    def test_every_published_row_from_domain_means_and_independent_critical_values(self):
        labels = {
            r.DOT: [("RL", "Code"), ("Code", "RA"), ("Code", "Q"), ("Cluster", "Code"),
                    ("ClusterAll", "Code"), ("Rotated", "Code")],
            r.PROMPT: [("Lexical", "Predicted"), ("Neural", "Predicted")],
            r.LEX: [("Lexical", "Agreement"), ("Lexical refit", "Agreement"),
                    ("Rotated, refit", "Agreement"), ("Rotated, fixed", "Agreement"),
                    ("Neural", "Agreement")],
        }
        pairs = {r.DOT: "RL-C2 C2-RA C2-Q Cluster-C2 ClusterAll-C2 T-C2",
                 r.PROMPT: "GL-PS GS-PS", r.LEX: "GL-A C-A B-A F-A GS-A"}
        expected = []
        for study in labels:
            data = self.data[study]
            levels = data["comparison"]["losses"]
            means = {x["path"]: sum(map(Decimal, x["domains"].values())) / 4 for x in levels}
            hits = {x["path"]: sum(x["by_domain"].values()) for x in levels}
            critical = Decimal(data["independent"]["critical"])
            for name, (first, second) in zip(pairs[study].split(), labels[study], strict=True):
                a, b = name.split("-")
                e, = [x for x in data["comparison"]["effects"] if (x["left"], x["right"]) == (a, b)]
                mean = means[a] - means[b]
                radius = critical * Decimal(e["sd"])
                expected.append(rf"{first} \(-\) {second} & \({mean:+.6f}\) & "
                                rf"\([{mean-radius:+.6f},{mean+radius:+.6f}]\) & "
                                rf"\({hits[b]-hits[a]:+d}\) \\")
        text = r.render(self.data)
        self.assertEqual([line for line in text.splitlines() if r"\(-\)" in line], expected)
        x = {v["path"]: Decimal(v["mean"]) for v in self.data[r.DOT]["comparison"]["losses"]}
        self.assertIn(f'{x["Z"] - x["Q"]:.6f} nats and quantization for another {x["C2"] - x["Z"]:.6f}',
                      " ".join(text.split()))

    def test_all_source_pins_and_changed_in_memory_records(self):
        self.assertEqual((len(r.SOURCES), r.SHARED),
                         (12, {"archive_report/result.json", "stream_keys/result.json"}))
        self.assertTrue(r.SHARED.isdisjoint(r.SOURCES))
        for pins in (r.SOURCES, r.SHARED_PINS):
            for key in pins:
                with self.subTest(name=key), patch.dict(pins, {key: "0" * 64}), self.assertRaises(ValueError):
                    r.load()
        self.reject((r.L_PLAN,), self.data[r.L_PLAN].replace("opposite parity", "same parity"), r.provenance)
        self.reject((r.DOT_PLAN,), self.data[r.DOT_PLAN] + "\n")
        self.reject((r.PROMPT, "proof"), "0" * 64, r.provenance)

    def test_fitting_and_panel_alignment(self):
        self.reject((r.BOOK, "documents"), 191, r.provenance)
        self.reject((r.DOT, "controls", "expanded_dot_error"), .001, r.provenance)
        self.reject((r.PROMPT, "registration", "neural"), 16384, r.provenance)
        self.reject((r.PROMPT, "registration", "heads", "L"), "x", r.provenance)
        self.reject((r.P_VAL, "binding", "partitions"), [192, 239], r.provenance)
        self.reject((r.FIT, "binding", "source", "binding", "training_neural"), 4096, r.provenance)
        self.reject((r.FIT, "binding", "source", "folds", "L_odd", "rows"), 192, r.provenance)
        self.reject((r.FIT, "fits", "control", "parameters"), 7, r.provenance)
        self.reject((r.FIT, "fits", "aligned", "penalized"), .001, r.provenance)
        self.reject((r.L_VAL, "binding", "sources"), "x", r.provenance)
        for key in (r.DOT, r.PROMPT, r.LEX):
            self.reject((key, "panel_digest"), "a" * 64, r.provenance)
            self.reject((key, "linked_targets"), self.data[r.L_VAL]["suffixes"], r.provenance)

    def test_shared_forecasts_and_study_specific_names(self):
        for first, last, shared in ((r.ARCHIVE, r.DOT, {"RL", "Q", "RA", "Cluster", "ClusterAll", "R16"}),
                                    (r.STREAM, r.PROMPT, {"GL", "GS", "GR"}),
                                    (r.PROMPT, r.LEX, {"GL", "GS", "PS"})):
            earlier = {x["path"]: x for x in self.data[first]["comparison"]["losses"]}
            current = {x["path"]: x for x in self.data[last]["comparison"]["losses"]}
            self.assertEqual({k for k in earlier.keys() & current if current[k] == earlier[k]}, shared)
        self.reject((r.PROMPT, "comparison", "losses", 0, "mean"), 3., lambda d: r.paired(d, r.LEX))
        other = self.data[r.PROMPT]["comparison"]["losses"][5]
        self.assertEqual(other["path"], "B")
        self.reject((r.LEX, "comparison", "losses", 4), other, lambda d: r.paired(d, r.LEX))

    def test_reject_family_and_endpoint_substitution(self):
        for key in (r.DOT, r.PROMPT, r.LEX):
            def check(d):
                r.paired(d, key)

            self.reject((key, "independent", "critical"), 1.96, check)
            self.reject((key, "independent", "effects"), 1, check)
            self.reject((key, "comparison", "draws"), 10000, check)
            self.reject((key, "comparison", "seed"), 42, check)
            prefix = (key, "comparison", "effects", 0)
            first = self.data[key]["comparison"]["effects"][0]
            self.reject((*prefix, "left"), first["right"], check)
            self.reject((*prefix, "simultaneous"), first["pointwise"], check)
            self.reject((*prefix, "fixed"), first["fixed"] + 1, check)
            self.reject((*prefix, "groups", "inside", "targets"), 0, check)
            self.reject((*prefix, "by_domain", "QA", "wins"), 17, check)
            self.reject((*prefix, "sd"), 0., check)
            self.reject((*prefix, "descriptive"), True, check)

    def test_all_decisions_recomputed_before_rounding(self):
        def check(d):
            studies = {key: r.paired(d, key) for key in r.PATHS}
            r.decisions(d, studies)

        for key in (r.DOT, r.PROMPT, r.LEX):
            for name, value in self.data[key]["comparison"]["checks"].items():
                self.reject((key, "comparison", "checks", name), not value, check)
        self.reject((r.LEX, "comparison", "checks", "excluded"), 1, check)
        dot, prompt, lex = [self.data[k]["comparison"]["effects"] for k in (r.DOT, r.PROMPT, r.LEX)]
        self.assertTrue(all(dot[i]["simultaneous"][0] > .020 for i in (1, 2)))
        self.assertTrue(all(dot[i]["mean"] >= .005 and dot[i]["simultaneous"][0] < 0
                            < dot[i]["simultaneous"][1] for i in (3, 4)))
        self.assertLess(prompt[0]["simultaneous"][1], 0.)
        self.assertLess(prompt[1]["simultaneous"][1], -.020)
        self.assertTrue(0. < lex[0]["simultaneous"][0] < lex[0]["simultaneous"][1] < .01)
        self.assertLess(lex[1]["simultaneous"][1], 0.)
        self.assertTrue(lex[2]["mean"] < .005 and lex[3]["simultaneous"][0] > 0.)
        self.assertLess(lex[4]["simultaneous"][0], -.020)

    def test_storage_is_distinct_from_work(self):
        text = " ".join(r.render(self.data).split())
        old = 16384 - 4096
        code_bytes = old * (1 + 160 * 2 // 8)
        book = 640*4 + 640*160*4 + 160*(4 + 3)*4 + 8
        grouped = 384*640*2 + 3072 + old
        mapping = 3*4096*64*2 + 248070*2
        self.assertLess(code_bytes, grouped)
        self.assertGreater(code_bytes + book, grouped)
        for number in (code_bytes, grouped, book, 258*40*old, mapping, 3840*8):
            self.assertIn(f"{number:,}", text)
        self.assertIn("every older position", text)
        self.assertIn("up to 32 comparisons of 64-bit codes", text)
        self.assertIn("do not establish a speedup", text)
        self.reject((r.BOOK, "checks", "2", "size"), 0, r.costs)
        self.reject((r.DOT, "archive_bytes", "C2"), grouped, r.costs)
        self.reject((r.BUDGET,), self.data[r.BUDGET].replace("126,812,160", "0"), r.costs)
        self.reject((r.LEX, "work", "prompt_bytes"), 4096*8, r.costs)
        self.reject((r.PROMPT, "work", "shared_bytes"), mapping - 248070*2, r.costs)
