"""Exercise the offline reader without Git, case files or a scheduler."""

from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from expense_review import sources as s


def ledger():
    body = (s.BASE / s.REPORTS / "qualification/billed-37.json").read_bytes()
    assert sha256(body).hexdigest() == s.LEDGER
    return json.loads(body)


def item(name, mode="100644"):
    return f"{mode} blob {'a'*64}\t{name}\0".encode()


def inventory(*items):
    return s.inventory(b"".join(items), ("d",), (".py", ".json", ".sh"))


class Tests(unittest.TestCase):
    def test_frozen_inventory(self):
        jobs, sources = s.attempts(ledger())
        self.assertEqual((len(jobs), len(sources)), (38, 7))

    def test_old_unresolved_status(self):
        bill = ledger()
        next(i for i in bill["attempts"] if i["status"] == "unresolved")["status"] = "job_succeeded"
        with self.assertRaises(ValueError):
            s.attempts(bill)

    def test_same_source_different_release(self):
        bill = ledger()
        bill["attempts"][0]["release"] = "f" * 64
        with self.assertRaises(ValueError):
            s.attempts(bill)

    def test_order_and_filter(self):
        entries = inventory(
            item("d/z.py"),
            item("d/tests/s.py"),
            item("d/doc.md"),
            item("d/assets/tests.json"),
            item("d/b.sh", "100755"),
        )
        self.assertEqual(list(entries), ["d/z.py", "d/assets/tests.json", "d/b.sh"])

    def test_bad_entry(self):
        for candidate in ("e/a.py", "d/../m.py", "d/./m.py", "d//m.py", "d/r.py"):
            with self.assertRaises(ValueError):
                inventory(item("d/r.py"), item(candidate))
        with self.assertRaises(ValueError):
            inventory(item("d/link.py", "120000"))

    def test_batch_bytes(self):
        oid = sha256(b"blob 3\x00a\nb").hexdigest()
        body = oid.encode() + b" blob 3\na\nb\n"
        batch = [("d/p.py", oid)]
        self.assertEqual(list(s.unpack(body, batch)), [("d/p.py", b"a\nb")])
        for wrong in (
            body + b"X",
            body[:-1],
            body[:-2] + b"c\n",
            body.replace(b"blob", b"tree"),
            body.replace(b" 3", b" 4"),
        ):
            with self.assertRaises(ValueError):
                list(s.unpack(wrong, batch))

    def test_manifest_order(self):
        rows = [("d/a.py", b"x\n"), ("d/y.json", b"{}\n")]
        manifest = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in rows)
        pin = sha256(manifest.encode()).hexdigest()
        with patch.object(s, "blobs", return_value=rows):
            self.assertEqual(s.replay("c" * 64, pin)["files"], 2)
        with patch.object(s, "blobs", return_value=rows[::-1]):
            with self.assertRaises(ValueError):
                s.replay("c" * 64, pin)

    def test_receipt_charge(self):
        jobs, _ = s.attempts(ledger())
        row = jobs["s17-lexical-s42"]
        receipt = dict(
            id=row["run"],
            attempts=1,
            scheduler_gpu_hours=0.0,
            **{k: row[k] for k in ("commit", "release", "spec")},
        )
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            s.match(jobs, {"score": {"receipt": receipt}})
