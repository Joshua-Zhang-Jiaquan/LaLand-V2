"""Fabricated scheduler records for the single post-training D2 diagnostic."""

from unittest import TestCase

from generated_device.allocation import scope, SLOT, FINAL
from qr7_capacity import ACTIVE, BEGIN, END, KEYS, TERMINAL


class PostTraining(TestCase):
    def setUp(self):
        self.final = {k: "private-" + k for k in FINAL}
        self.qr7 = {k: "private-" + k for k in KEYS}
        self.rows = {
            k: dict(id=v, status="job_succeeded", hours=1.1)
            for k, v in self.final.items()
        }
        self.rows.update(
            {
                k: dict(id=v, status="job_running", hours=0.01)
                for k, v in self.qr7.items()
            }
        )
        self.params = dict(now=BEGIN, external=8, final=self.final, qr7=self.qr7)
        self.raw = dict(
            states=self.rows,
            committed=40,
            research_committed=32,
            research_running=32,
            other_group_commitments=8,
        )

    def read(self):
        return scope(self.raw, **self.params)

    def test_before_and_after(self):
        self.assertEqual(
            self.read(),
            dict(
                original=0,
                qr7=32,
                running=32,
                independent=8,
                service=40,
                total=32,
                with_proposal=40,
            ),
        )
        self.params["diagnostic"] = "d2-id"
        with self.assertRaisesRegex(ValueError, "missing"):
            self.read()
        for status in ACTIVE | TERMINAL:
            self.rows[SLOT] = dict(status=status, id="d2-id", hours=0.5)
            n = 8 if status in ACTIVE else 0
            self.raw.update(
                committed=40 + n,
                research_committed=32 + n,
                research_running=32 + 8 * (status == "job_running"),
            )
            self.assertEqual(self.read()["original"], n)
            self.assertEqual(self.read()["with_proposal"], 32 + n)
        self.params.pop("diagnostic")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.read()

    def test_wrong_receipt_or_state(self):
        for key in (next(iter(self.final)), next(iter(self.qr7))):
            original = self.rows[key]
            for change in (
                dict(id="replaced"),
                dict(hours=float("nan")),
                dict(hours=True),
                dict(id=next(v["id"] for k, v in self.rows.items() if k != key)),
            ):
                self.rows[key] = dict(original, **change)
                with self.assertRaises(ValueError):
                    self.read()
            del self.rows[key]
            with self.assertRaises(ValueError):
                self.read()
            self.rows[key] = original
        for status in (ACTIVE | TERMINAL) - {"job_succeeded"}:
            self.rows[next(iter(self.final))]["status"] = status
            with self.assertRaisesRegex(ValueError, "unfinished"):
                self.read()

    def test_cross_check_service(self):
        for key in set(self.raw) - {"states"}:
            self.raw[key] += 8
            with self.assertRaisesRegex(ValueError, "service counts"):
                self.read()
            self.raw[key] -= 8
        for key in ("unknown/001", SLOT[:-1] + "2", "iterative-v4-f1-s42/010"):
            self.rows[key] = dict(id="unknown", status="job_restarting", hours=0)
            self.raw.update(committed=48, research_committed=40)
            with self.assertRaises(ValueError):
                self.read()
            del self.rows[key]

    def test_expiry(self):
        for now in (BEGIN - 1, END, True):
            self.params["now"] = now
            with self.assertRaises(ValueError):
                self.read()
        self.params.update(now=END, external=0)
        self.raw.update(
            committed=0,
            research_committed=0,
            research_running=0,
            other_group_commitments=0,
        )
        for key in self.qr7:
            self.rows[key]["status"] = "job_stopped"
        self.assertEqual(self.read()["with_proposal"], 8)
