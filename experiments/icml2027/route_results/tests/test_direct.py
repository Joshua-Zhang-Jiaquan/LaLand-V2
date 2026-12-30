"""Synthetic counters bound to the public generation report. No replay or model."""

import math
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from route_results import direct, report

RECEIPT = "ab" * 32


def _panel(expected):
    n = expected["queries"]
    row = dict(
        units=expected["documents"],
        queries=n,
        accepted=expected["accepted"],
        rejected=expected["declined"],
        first=expected["joint_first"],
        exact=expected["joint_exact"],
        mismatched_queries=0,
        passed=True,
        max_first_nll_error=1e-5,
        max_causal_nll_error=0.0,
        bank_preparations=n,
        prepared_blocks=n,
        key_pages=3 * n,
        value_pages=3 * n,
        index_queries=n,
        gate_decisions=n,
        pointer_extra_lookups=n,
        gate_id_pages=2 * n,
        gate_visible_pages=n,
        copy_id_pages=2 * n,
        reveal_rounds=4 * n,
        generated_slots=32 * n,
    )
    for field in (
        "lexical_pair",
        "protected_pair",
        "decision",
        "chosen_pair",
        "first",
        "exact",
        "bank",
        "work",
        "first_nll",
        "causal_nll",
    ):
        row[field + "_mismatches"] = 0
    return row


def _summary(a, b):
    overall = {}
    for key in b:
        value = a[key]
        if key == "passed":
            overall[key] = value and b[key]
        elif key.startswith("max_"):
            overall[key] = max(value, b[key])
        else:
            overall[key] = value + b[key]
    return dict(linked=a, single=b, overall=overall, tolerance_nats=1e-5, passed=overall["passed"])


class DirectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = report.load(report.G)

    def setUp(self):
        totals = self.parent["results"]["totals"]
        self.a, self.b = _panel(totals["linked"]), _panel(totals["single"])

    def reviewed(self):
        return dict(self.parent, receipt=RECEIPT, execution=_summary(self.a, self.b))

    def sidecar(self, data=None):
        row = self.reviewed() if data is None else data
        return dict(
            parent_sha256=report.PUBLISH[report.G],
            reviewed_sha256=report.sha(report.encode(row)),
            receipt=row["receipt"],
            execution=row["execution"],
        )

    def export_check(self, passed):
        with TemporaryDirectory() as folder:
            a, b = (Path(folder).resolve() / name for name in ("a", "b"))
            for path in (a, b):
                path.write_bytes(report.encode(self.reviewed()))
            evidence = direct.export(a, b, RECEIPT)
            self.assertEqual(evidence, self.sidecar())
            self.assertIs(direct.verify(evidence), passed)

    def test_threshold_inclusive(self):
        self.export_check(True)

    def test_valid_negative_with_overlapping_discrepancies(self):
        a = self.a
        a.update(
            mismatched_queries=2,
            passed=False,
            decision_mismatches=1,
            accepted=a["accepted"] + 1,
            rejected=a["rejected"] - 1,
            first_mismatches=2,
            exact_mismatches=1,
            exact=a["exact"] - 1,
            chosen_pair_mismatches=1,
            lexical_pair_mismatches=1,
            bank_mismatches=1,
            bank_preparations=a["bank_preparations"] + 1,
            work_mismatches=1,
            gate_id_pages=a["gate_id_pages"] - 1,
            causal_nll_mismatches=1,
            max_causal_nll_error=math.nextafter(1e-5, 1.0),
        )
        self.export_check(False)

    def test_two_local_work_errors_can_cancel_in_the_total(self):
        self.b.update(bank_mismatches=2, mismatched_queries=2, passed=False)
        self.assertFalse(direct.verify(self.sidecar()))

    def test_malformed_panel_even_if_rehashed(self):
        n = self.a["queries"]
        for change in (
            dict(units=31),
            dict(queries=n - 1),
            dict(passed=1),
            dict(rejected=self.a["rejected"] + 1),
            dict(accepted=self.a["accepted"] + 1, rejected=self.a["rejected"] - 1),
            dict(first=0),
            dict(exact=0),
            dict(private_rows=[]),
            dict(first_mismatches=False),
            dict(bank_preparations=n + 1),
            dict(copy_id_pages=0),
            dict(reveal_rounds=3 * n),
            dict(max_first_nll_error=1.001e-5),
            dict(max_causal_nll_error=-1.0),
            dict(max_first_nll_error=0),
            dict(passed=False, mismatched_queries=1),
            dict(passed=False, mismatched_queries=1, first_mismatches=1),
            dict(passed=False, mismatched_queries=1, exact_mismatches=2),
            dict(passed=False, mismatched_queries=1, causal_nll_mismatches=1),
            dict(passed=False, mismatched_queries=1, bank_mismatches=1, key_pages=0),
        ):
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                data = dict(
                    self.parent, receipt=RECEIPT, execution=_summary(dict(self.a, **change), self.b)
                )
                direct.verify(self.sidecar(data))

    def test_wrong_verdict_or_aggregate(self):
        for field, value in (
            ("receipt", "wrong"),
            ("tolerance_nats", 1e-4),
            ("passed", False),
            ("private", []),
            ("overall", dict(self.reviewed()["execution"]["overall"], first=0)),
            ("overall", dict(self.reviewed()["execution"]["overall"], max_first_nll_error=0.0)),
        ):
            data = self.reviewed()
            data["execution"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                direct.verify(self.sidecar(data))
        for field in ("parent_sha256", "reviewed_sha256", "receipt", "extra"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                direct.verify(dict(self.sidecar(), **{field: "ff" * 32}))

    def test_distinct_canonical_files_and_exact_parent(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            a, b, alias = (root / name for name in ("a", "b", "alias"))
            raw = report.encode(self.reviewed())
            a.write_bytes(raw)
            b.write_bytes(raw)
            alias.hardlink_to(a)
            for path, receipt in ((a, RECEIPT), (alias, RECEIPT), (b, "00" * 32)):
                with self.assertRaises(ValueError):
                    direct.export(a, path, receipt)
            b.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                direct.export(a, b, RECEIPT)
            a.write_bytes(b.read_bytes())
            with self.assertRaises(ValueError):
                direct.export(a, b, RECEIPT)
            bad = deepcopy(self.reviewed())
            bad["results"]["totals"]["linked"]["joint_first"] += 1
            for row in (
                bad,
                dict(self.reviewed(), source={}),
                dict(self.reviewed(), development_component_passed=1),
                dict(self.reviewed(), receipt=None),
                dict(self.reviewed(), private=[]),
            ):
                for p in (a, b):
                    p.write_bytes(report.encode(row))
                with self.assertRaises(ValueError):
                    direct.export(a, b, RECEIPT)
