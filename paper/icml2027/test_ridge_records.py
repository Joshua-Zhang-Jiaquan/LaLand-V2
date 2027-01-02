"""Independent arithmetic checks using the public aggregate records only."""

from copy import deepcopy
from decimal import Decimal
import re
from unittest import TestCase
from unittest.mock import patch

import ridge_records as r
from verify import inventory


def average(record):
    return sum(map(Decimal, record["domains"].values())) / 4


class RidgeRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = r.load()

    def reject(self, path, value, check=r.render):
        altered = deepcopy(self.d)
        target = altered
        for key in path[:-1]:
            target = target[key]
        self.assertNotEqual(target[path[-1]], value)
        target[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            check(altered)

    def test_inventory_and_emitted_bytes(self):
        text = r.render(self.d)
        self.assertEqual(inventory(text), (1, 9))
        self.assertEqual(text.count(r"\subsection{"), 1)
        self.assertEqual(text.count(r"\label{app:ridge}"), 1)
        self.assertEqual(text.count(r"\label{tab:ridge}"), 1)
        self.assertEqual(text.count(r"\ref{tab:ridge}"), 1)
        self.assertEqual(text.count(r"\["), 1)
        self.assertNotRegex(re.sub(r"\\(?:label|ref)\{[^}]+\}", "", text),
                            r"[:;]|@[A-Z0-9_]+@|github|/tmp|[0-9a-f]{40}|newcommand")
        flat = " ".join(text.split())
        for phrase in ("step 11,778", "79 candidates", "64-dimensional", "0.25I",
                       r"\frac{64}{\max(64,t)}", r"\sum_{j<t}q_j q_j^\top", r"\sqrt{c}",
                       "their mean and the most recent address", "192 training histories",
                       "56-coefficient", "256 tokens of 64 reused 16K", "14 loss contrasts",
                       "20,000 paired", "12,288 tokens", r"\(+4{,}096\) and \(-4{,}096\)",
                       "946 targets", "16,384 targets", "0.010 threshold", "below 0.002"):
            self.assertIn(phrase, flat)
        r.verify()
        with patch.object(r, "TEX") as artifact:
            artifact.read_bytes.return_value = text.replace("0.25I", "0.5I").encode()
            with self.assertRaises(ValueError):
                r.verify()

    def test_all_displayed_estimates_from_domains(self):
        # Reconstruct every joint endpoint from domain scores, the independent
        # critical value and the released bootstrap standard deviations.
        result = self.d[r.RESULT]
        panel = result["comparison"]
        text = " ".join(r.render(self.d).split())
        means = {item["path"]: average(item) for item in panel["losses"]}
        critical = Decimal(result["independent"]["critical"])

        def recover(a, b):
            rows = [e for e in panel["effects"] if (e["left"], e["right"]) == (a, b)
                    and "group" not in e]
            self.assertEqual(len(rows), 1)
            delta = means[a] - means[b]
            half = critical * Decimal(rows[0]["sd"])
            return f"{delta:.6f}", rf"\([{delta-half:.6f},{delta+half:.6f}]\)"

        for path in ("O", "D", "T", "C2", "C4", "P", "L", "R"):
            gain, ci = recover(path, "E")
            self.assertIn(f"{path} & {means[path]:.6f} & {gain} & {ci}", text)
        self.assertIn(f"E & {means['E']:.6f} & --- & ---", text)
        gain, ci = recover("C2", "C4")
        self.assertEqual((gain, ci), ("0.005090", r"\([0.002647,0.007532]\)"))
        self.assertIn("50 histories, saving " + gain, text)
        self.assertIn(ci, text)
        self.assertIn("0.000813, below", text)
        far = panel["effects"][11]
        contribution = sum(Decimal(panel["effects"][8]["by_domain"][d]["groups"]["far"]["gain"])
                           * far["by_domain"][d]["targets"] for d in far["domains"]) / 16384
        width = critical * Decimal(far["sd"])
        self.assertIn(rf"{contribution:.6f} nats \([{contribution-width:.6f},{contribution+width:.6f}]\)", text)
        x = self.d[r.PRIOR]["comparison"]["readers"]["X"]["domains"]
        contextual = sum(Decimal(v["nll"]) for v in x.values()) / 4
        self.assertIn(f"{means['E'] - contextual:.6f} nats above", text)

    def test_pins_and_relinked_inputs(self):
        self.assertEqual((len(r.SOURCES), r.SHARED), (8, set()))
        for name in r.SOURCES:
            with self.subTest(name=name), patch.dict(r.SOURCES, {name: "0" * 64}), self.assertRaises(ValueError):
                r.load()
        self.reject((r.RESULT, "binding", "sources", r.PLAN), "0" * 64, r.provenance)
        self.reject((r.RESULT, "binding", "records"), "0" * 64, r.provenance)
        self.reject((r.RESULT, "linked_targets"), self.d[r.VAL]["suffixes"], r.provenance)
        self.reject((r.RESULT, "panel_digest"), self.d[r.VAL]["panel"], r.provenance)
        self.reject((r.VAL, "binding", "interval"), [192, 241], r.provenance)
        self.reject((r.PRIOR, "binding", "training_validation"), "f" * 64, r.provenance)
        self.reject((r.FIT, "binding"), "a" * 64, r.provenance)
        self.reject((r.RESULT, "verification", "worst", "prefix"), .01, r.provenance)
        self.reject((r.PLAN,), self.d[r.PLAN].replace("−4096", "+4096"), r.provenance)

    def test_fixed_head_and_fit_provenance(self):
        modes = self.d[r.FIT]["modes"]
        self.reject((r.FIT, "modes", "E", "coefficients"), modes["T"]["coefficients"], r.provenance)
        self.reject((r.FIT, "modes", "D", "rank"), 55, r.provenance)
        self.reject((r.FIT, "modes", "T", "inputs", "targets"), "0" * 64, r.provenance)
        self.reject((r.FIT, "modes", "E", "objective"), modes["E"]["train_nll"], r.provenance)
        prior = self.d[r.PRIOR]["comparison"]
        # P used two iterations of T in the first study. It now uses E's head.
        self.reject((r.RESULT, "comparison", "losses", 8, "mean"), prior["readers"]["P"]["nll"])
        self.reject((r.RESULT, "comparison", "losses", 4, "mean"), prior["readers"]["T"]["nll"])

    def test_no_interval_substitution(self):
        family = self.d[r.RESULT]["comparison"]
        early = self.d[r.PRIOR]["comparison"]["loss"]["effects"][3]
        self.assertEqual((early["left"], early["right"]), ("O", "E"))
        self.assertAlmostEqual(early["mean"], family["effects"][0]["mean"])
        path = (r.RESULT, "comparison", "effects")
        self.reject((*path, 0, "simultaneous"), early["simultaneous"])
        self.reject((*path, 5, "simultaneous"), family["effects"][5]["pointwise"])
        self.reject((*path, 7, "wins"), 49)
        self.reject((*path, 8, "sd"), 0.)
        self.reject((r.RESULT, "independent", "critical"), 1.96)

    def test_interventions_and_decisions(self):
        def check(d):
            s = d[r.RESULT]["comparison"]
            r.contrasts(s, {x["path"]: x for x in s["losses"]})

        path = (r.RESULT, "comparison")
        self.reject((*path, "effects", 11, "denominator"), 946, check)
        self.reject((*path, "effects", 12, "targets"), 945, check)
        self.reject((*path, "effects", 13, "left"), "L", check)
        self.reject((*path, "effects", 9, "groups", "far", "gain"), .01, check)
        self.reject((*path, "effects", 5, "simultaneous"), [.00014, .002], check)
        self.reject((*path, "effects", 7, "simultaneous"), [0., .00753], check)
        self.reject((*path, "checks", "older_binding"), True, check)
        self.reject((*path, "checks", "four_step"), False, check)

    def test_paired_cpu_cost_and_scope(self):
        text = " ".join(r.render(self.d).split())
        panel = self.d[r.COST]["clocks"]["clocks"]["cpu"]["score"]
        for phrase in ("same 64 histories", "six solver orders on one CPU thread",
                       "process times through scoring", r"41.976\,ms for C4", r"39.490\,ms for E",
                       "median C4/E ratio of 1.061571", r"95\% bootstrap interval \([1.060428,1.063224]\)",
                       "faster on 0/64 histories", r"10\% median savings", "C2/E ratio was 0.832992",
                       "prompt ingestion", "memory reads and writes", "batched scoring",
                       "excludes F2, key projection, candidate search, O, I/O", "output release"):
            self.assertIn(phrase, text)
        for name in ("C2", "C4"):
            trial = panel["ratios"][name + "/E"]
            # The ratio of pooled medians is a different estimate.
            pooled = panel["paths"][name]["median_ns"] / panel["paths"]["E"]["median_ns"]
            self.assertIn(f"{trial['median']:.6f}", text)
            self.assertNotIn(f"{pooled:.6f}", text)
        for arm in ("C4", "E"):
            ms = Decimal(panel["paths"][arm]["median_ns"]) / Decimal(10**6)
            self.assertIn(rf"{ms:.3f}\,ms", text)

    def test_cost_receipts(self):
        path = (r.COST, "binding")
        self.reject((*path, "previous", "targets"), "1" * 64, r.timing)
        self.reject((*path, "sources", r.COST_PLAN), "0" * 64, r.timing)
        self.reject((*path, "sources", r.RESULT), "0" * 64, r.timing)
        self.reject((*path, "history"), self.d[r.PRIOR]["records"], r.timing)
        self.reject((*path, "paths"), ["T", "C4", "E"], r.timing)
        self.reject((*path, "units"), "ms", r.timing)
        self.reject((*path, "threads"), 2, r.timing)
        self.reject((r.COST, "panel_digest"), self.d[r.VAL]["panel"], r.timing)
        self.reject((r.COST, "entries"), 516667, r.timing)
        self.reject((r.COST, "verification", "absolute"), .001, r.timing)

    def test_cpu_primary_cannot_be_replaced(self):
        path = (r.COST, "clocks")
        self.reject((*path, "primary"), "cpu/trace/C4/E", r.timing)
        self.reject((*path, "repetitions"), 5, r.timing)
        self.reject((*path, "checks", "pass"), True, r.timing)
        cpu = (*path, "clocks", "cpu", "score")
        self.reject((*cpu, "ratios", "C4/E", "faster"), 1, r.timing)
        self.reject((*cpu, "ratios", "C4/E", "ci95"), [.999, 1.062], r.timing)
        self.reject((*cpu, "paths", "C4", "median_ns"), 30.e6, r.timing)
        # Substitution can preserve every qualitative check. Pin the published cells.
        clock = self.d[r.COST]["clocks"]["clocks"]
        self.reject(cpu, clock["wall"]["score"])
        self.reject((*cpu, "ratios"), clock["cpu"]["trace"]["ratios"])
