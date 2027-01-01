"""Public 131K regression, synthetic perturbations and absent later-stage pins."""

from copy import deepcopy
from unittest import TestCase

import endpoint_records as r
from verify import inventory


class Endpoint(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = r.load()

    def test_archived_interim(self):
        result = r.report(self.archive)[11394]
        gain = result["credited_hours"]["effects"]["interpolated"]["relative"]
        self.assertAlmostEqual(gain["mean"], 0.003593915607513394)
        self.assertEqual(gain["ci95"], [0.0017092685248399169, 0.005397073714327951])
        self.assertTrue(gain["positive_lower"])
        self.assertFalse(gain["estimate_at_target"] or gain["lower_above_target"])
        self.assertAlmostEqual(result["history"]["mean"], -0.02240593433380127)
        self.assertEqual((result["latest"], result["stale"]), (26/40, 14/40))
        self.assertAlmostEqual(result["gap"]["mean"], 0.7436800113836812)
        text = r.render(self.archive)
        for value in ("11,394", "131,072", "0.359", "N/N", "65.0", "35.0",
                      "Qwen3.5-4B", "cannot confirm", "10,000"):
            self.assertIn(value, text)
        self.assertNotIn("11,650", text)
        self.assertEqual(text.count(r"\begin{tabular}"), 1)
        self.assertEqual(inventory(text), (1, 10))

    def test_fail_closed(self):
        for n in (11650, 11778):
            self.assertEqual(len(r.required(n)), 8 if n == 11650 else 16)
            for pins in (None, {}, dict.fromkeys(r.required(n), r.FIXTURE[r.files(11394)[1]])):
                with self.assertRaises(ValueError):
                    r.load(n, pins)
        for n in (11002, 11514, 11770, 11394.0):
            with self.assertRaises(ValueError):
                r.load(n)
        with self.assertRaises(ValueError):
            r.load(11394, r.FIXTURE)

    def test_cross_link_failures(self):
        w, t, q, a, _, gate, *_ = r.files(11394)
        fx = (t, "results", "F", "credited_hours")
        effect = (*fx, "effects", "interpolated", "relative")
        for path in (
            (w, "positions"),
            (w, "results", "ordinary", "metrics", "nll", "F2_full", "ci95", 1),
            (w, "results", "constructed", "metrics", "nll", "F2_gain", "mean"),
            (w, "results", "injected", "arms", "F2", "all", "stale"),
            (w, "results", "injected", "arms", "F2", "chinese", "latest"),
            (gate, "reports", "11394"),
            (gate, "primary", "domains", "english", "native16"),
            (gate, "passed"),
            (a, "current", "observations", 0, "sha256"),
            (a, "current", "observations", 1, "boundary"),
            (q, "readers", "F2", "header", "identity", "checkpoint"),
            (q, "readers", "F2", "gap", "base", "mean"),
            (q, "qwen", "base", "mean"),
            (t, "inputs", "all-11394.json"),
            (t, "boundaries", "F2", "11394"),
            (t, "primary"),
            (t, "eligible_for_selection"),
            (*fx, "brackets", "F2", "later_weight"),
            (*fx, "budget"),
            (*fx, "observed_signs_disagree"),
            (*effect, "lower_above_target"),
            (*effect, "target"),
            (*effect, "mean"),
            (*effect, "ci95", 0),
        ):
            with self.subTest(path=path):
                archive = deepcopy(self.archive)
                obj = archive[2]
                for k in path[:-1]:
                    obj = obj[k]
                x = obj[path[-1]]
                obj[path[-1]] = (not x if type(x) is bool else x[::-1] if type(x) is str else x + 1)
                with self.assertRaises(ValueError):
                    r.report(archive)

    def test_no_overlap_cannot_use_equal_exposure_as_matched(self):
        # Shift the second clock beyond the first reader's endpoint. Keep
        # the real equal-position scores and require all matched cells absent.
        _, _, docs = deepcopy(self.archive)
        _, cost, _, wide, *_ = [docs[k] for k in r.files(11394)]
        clock = "credited_hours"
        item = cost["results"]["F"][clock]
        for times in cost["costs"].values():
            times["F2"][clock] += item["budget"]
        item["cost"] += item["budget"]
        item["start_costs"]["F2"] += item["budget"]
        item["brackets"]["F2"] = None
        item.update(overhead_hours=item["cost"]-item["budget"],
                    relative_overhead=item["cost"]/item["budget"]-1,
                    first_interval=None, observed_signs_disagree=None, caution=True,
                    bracketed=False, reason="before_first")
        rows = {(11394, a): wide["results"]["effects"]["all"][a+"_16K"] for a in r.ARMS[:2]}
        with self.assertRaises(ValueError):
            r.match(11394, cost, rows, clock)
        item["effects"] = {"same": item["effects"]["same"]}
        self.assertFalse(r.match(11394, cost, rows, clock)["bracketed"])


class EndpointLayout(TestCase):
    """Synthetic post-check records exercise both later table layouts offline."""

    @staticmethod
    def rows():
        rows = {}
        for i, step in enumerate((11394, 11650, 11778)):
            rel = dict(
                mean=0.005 + i * 0.001,
                ci95=[0.004 + i * 0.001, 0.008 + i * 0.001],
                estimate_at_target=True,
                lower_above_target=i == 2,
            )
            rows[step] = dict(
                credited_hours=dict(
                    budget=100.0 + i * 50,
                    bracketed=True,
                    caution=i == 1,
                    effects=dict(interpolated=dict(relative=rel)),
                ),
                history=dict(mean=-0.045, ci95=[-0.125, 0.035]),
                gap=dict(mean=0.013, ci95=[0.003, 0.023]),
                latest=0.55, stale=0.35,
                reference=dict(mean=1.234),
            )
        return rows

    def test_two_and_three_stage_tables(self):
        for through in (11650, 11778):
            rows = {n: row for n, row in self.rows().items() if n <= through}
            text = r._render(rows)
            self.assertEqual(inventory(text), (1, 10))
            self.assertIn(r"\begin{table}[!ht]", text)
            self.assertIn(r"\caption{", text)
            self.assertEqual(text.count(r"\label{tab:endpoint}"), 1)
            self.assertNotIn(r"\begin{center}", text)
            self.assertIn(r"\begin{tabular}{@{}l" + "r" * len(rows) + "@{}}", text)
            table = text.split(r"\toprule")[1].split(r"\bottomrule")[0]
            lines = [s for s in table.splitlines() if s.endswith(r"\\")]
            self.assertEqual(len(lines), 11)
            for line in lines:
                self.assertEqual(line.count(" & "), len(rows))
            self.assertEqual(lines[0], "Step & " + " & ".join(f"{n:,}" for n in rows) + r" \\")
            self.assertIn(r"\(+0.600\)\textsuperscript{*}", table)
            self.assertIn(r"\([0.500,\!0.900]\)", table)
            self.assertIn(r"\([-0.125,\!0.035]\)", table)
            self.assertIn(r"\(+0.013\)", table)
            self.assertIn("55.0/35.0", table)
            self.assertEqual(table.count("Y/N"), 2)
            self.assertEqual(table.count("Y/Y"), int(through == 11778))
            self.assertEqual("524,288" in table, through == 11778)
            self.assertNotIn("%", table.replace(r"\%", ""))

    def test_missing_cost_overlap_and_partial_records(self):
        rows = self.rows()
        rows[11650]["credited_hours"] = dict(budget=120.0, bracketed=False, caution=True)
        text = r._render(rows)
        self.assertEqual(text.count("---"), 3)
        self.assertNotIn(r"\textsuperscript{*}", text)
        self.assertIn("Target & Y/N & --- & Y/Y", text)
        self.assertIn("H100 hours & 100.0 & 120.0 & 200.0", text)
        del rows[11650]
        with self.assertRaises(ValueError):
            r._render(rows)

    def test_public_dependencies(self):
        for through, count in ((11394, 34), (11650, 53), (11778, 70)):
            self.assertEqual(len(r.sources(through)), count)
            self.assertTrue(set(r.FIXTURE).issubset(r.sources(through)))
            self.assertTrue(set(r.required(through)).issubset(r.sources(through)))
        extra = r.sources(11778) - r.sources(11650)
        self.assertIn("wide_language/evidence/all-11770.json", extra)
        self.assertIn("boundary_snapshot/evidence/H2-11778.json", extra)
