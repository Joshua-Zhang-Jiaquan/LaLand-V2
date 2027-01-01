"""Generated reciprocal pairs only. No model or private evidence is needed."""

from base64 import b64encode
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from opening_influence import analysis as a, table


def payload(i):
    # Distinct constants for each channel in direction zero. Direction one
    # contributes one altered token in the native crop and no other effect.
    x = [float(j * j) for j in range(18) for _ in range(256)] + [0.0] * (18 * 256)
    x[17 * 256 : 18 * 256] = [100.0] * 256
    x[-18 * 256] = 512.0
    return dict(
        index=i,
        likelihood=b64encode(a.FORMAT.pack(*x)).decode(),
        flags=[[[False] * 8 for _ in range(7)] for _ in range(2)],
        ordered=sha256(str(i).encode()).hexdigest(),
    )


def archive(folder):
    header = {"fixture": True}
    records = [payload(i) for i in range(20)]
    receipt = sha256()
    for name, body in zip(a.FILES, [header, *records], strict=True):
        path = folder / name
        path.write_text(json.dumps(body) + "\n")
        receipt.update(f"{sha256(path.read_bytes()).hexdigest()}  {name}\n".encode())
    raw = json.dumps([r["ordered"] for r in records], separators=(",", ":")).encode()
    return dict(binding=header, receipt=receipt.hexdigest(), ordered=sha256(raw).hexdigest())


def fixture():
    # Length has 1 positive English pair and 10 negative Chinese pairs.
    series = [10.0] + [0.0] * 9 + [-0.4] * 10
    pairs = [dict.fromkeys(a.TERMS, x) for x in series]
    for r in pairs:
        r.update(live_identity=0.25, exchange_minus_length=0.25 - r["live_length"])
    ref = {
        k: dict(mean=0.3, by_domain=dict(en=1.0, zh=-0.4))
        for k in a.TERMS
        if k != "exchange_minus_length"
    }
    ref["live_identity"] = dict(mean=0.25, by_domain=dict(en=0.25, zh=0.25))
    for r in ref.values():
        r["ci95"] = [-0.1, 1.0]
    return a.summarize(pairs), dict(results=dict(effects=dict(all=ref)))


class Influence(unittest.TestCase):
    def test_public_parent(self):
        self.assertEqual(a.evidence(a.PIN)["receipt"], a.RECEIPT)
        with self.assertRaises(ValueError):
            a.evidence("a" * 64)

    def test_layout_and_archive_integrity(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            prior = archive(folder)
            pairs = a._archive(folder, prior)
            self.assertEqual(len(pairs), 20)
            self.assertEqual(
                pairs[0],
                dict(
                    live_length=-7.0,
                    live_identity=52.5,
                    exchange_minus_length=59.5,
                    off_length=-12.0,
                    off_identity=59.5,
                    live_feedback_length=9.0,
                    live_feedback_identity=-14.0,
                    linear=87.5,
                ),
            )
            for key, bad in (("ordered", "0" * 64), ("binding", {})):
                with self.assertRaises(ValueError):
                    a._archive(folder, {**prior, key: bad})
            (folder / a.FILES[-1]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "receipt"):
                a._archive(folder, prior)

    def test_malformed_pairs(self):
        record = payload(0)
        with self.assertRaises(ValueError):
            a._decode(record, 1)
        for index, value in ((1, float("nan")), (7, -0.1), (17 * 256, 101.0)):
            x = [0.0] * (2 * 18 * 256)
            x[index] = value
            raw = b64encode(a.FORMAT.pack(*x)).decode()
            with self.assertRaises(ValueError):
                a._decode(dict(record, likelihood=raw), 0)
        record["flags"][1][6][0] = True
        with self.assertRaises(ValueError):
            a._decode(record, 0)

    def test_balanced_deletions_and_joint_count(self):
        d, prior = fixture()
        a.verify(d, prior)
        self.assertEqual(d["native_joint_positive"], 1)
        self.assertEqual(d["both_negative_on_deletion"], 0)
        r = d["effects"]["live_length"]
        self.assertEqual((r["positive"], r["tied"], r["median"]), (1, 9, -0.2))
        lo, hi = r["drop_one_range"]
        self.assertAlmostEqual(lo, -0.2)
        self.assertAlmostEqual(hi, (10 / 9 - 0.4) / 2)
        self.assertAlmostEqual(d["effects"]["exchange_minus_length"]["mean"], -0.05)

    def test_shared_influential_pair(self):
        series = [10.0] + [-0.1] * 19
        pairs = [dict.fromkeys(a.TERMS, x) for x in series]
        self.assertEqual(a.summarize(pairs)["both_negative_on_deletion"], 1)
        pairs[0]["live_identity"], pairs[1]["live_identity"] = -0.1, 10.0
        self.assertEqual(a.summarize(pairs)["both_negative_on_deletion"], 0)
        d, prior = fixture()
        with self.assertRaises(ValueError):
            a.verify({**d, "both_negative_on_deletion": 1}, prior)

    def test_corruptions(self):
        d, prior = fixture()
        for key, value in (("native_joint_positive", 2), ("step", 11770), ("cases", [])):
            with self.assertRaises(ValueError):
                a.verify({**d, key: value}, prior)
        for key, value in (
            ("by_domain", dict(en=1.1, zh=-0.5)),
            ("mean", 0.2),
            ("positive", True),
            ("drop_one_range", [0.5, 1.0]),
            ("median", float("inf")),
        ):
            bad = deepcopy(d)
            bad["effects"]["live_length"][key] = value
            with self.assertRaises(ValueError):
                a.verify(bad, prior)

    def test_markdown_receipt(self):
        d, prior = fixture()
        with TemporaryDirectory() as root, patch.object(table, "evidence", return_value=prior):
            path = Path(root) / "summary.json"
            path.write_text(json.dumps(d))
            pin = sha256(path.read_bytes()).hexdigest()
            text = table.load(path, pin)
            self.assertIn("**1 of 20 pairs**", text)
            self.assertIn("[-0.200000, +0.355556]", text)
            self.assertNotIn("pair-", text)
            with self.assertRaises(ValueError):
                table.load(path, "b" * 64)
