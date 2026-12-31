"""Generated aggregate receipts and language/revision outcomes only."""

from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from within_width import analysis as a
from within_width.metrics import compare
from window_gain import ARMS, STRATA, TRIALS, digest


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False))
    return a.file_hash(path)


def scores(rows):
    out = {}
    for k in ("short", "long"):
        s = {name: sum(r[k][name] for r in rows) / len(rows) for name in rows[0][k]}
        out[k] = dict(s, perplexity=math.exp(s["nll"]), bits_per_byte=s["nll"] / math.log(2))
    return dict(out, short_minus_full_nll=out["short"]["nll"] - out["long"]["nll"])


def fixture(arm, end, cap=65536):
    j = ARMS.index(arm)
    trials, constructed, ordinary, domains = [], [], [], {}
    for d in STRATA:
        for size, dest in ((64, ordinary), (20, constructed)):
            if size == 20 and d not in STRATA[:2]:
                continue
            for i in range(size):
                x = 3.75 + j / 16 + (i % 4) / 32
                scores0 = dict(first=3.0, accuracy=0.25, first_accuracy=0.5, background=0.5)
                dest.append(
                    dict(
                        domain=d,
                        id=i,
                        span=cap if size == 20 else 16384,
                        source=digest([size, d, i]),
                        suffix=digest(["suffix", d, i]),
                        tokens=256,
                        bytes=256,
                        short=dict(scores0, nll=x - j * end / 8),
                        long=dict(scores0, nll=x - 0.25 - j * end / 4),
                    )
                )
        info = domains[d] = scores([r for r in ordinary if r["domain"] == d])
        if d not in STRATA[:2]:
            continue
        info["constructed"] = scores([r for r in constructed if r["domain"] == d])
        for i in range(20):
            latest, stale = i < 10, 10 <= i < 19
            if arm == "F2" and end:
                if i in (0, 19):
                    latest, stale = False, True
                if i == 10 or (i == 11 and d == "english"):
                    latest, stale = True, False
            if arm == "H2" and end and i == 0:
                latest, stale = False, False
            row = dict.fromkeys(TRIALS, 1)
            row.update(
                domain=d,
                id=i,
                source=digest(["trial", d, i]),
                span=cap,
                gap=cap // 2 + 1,
                latest=int(latest),
                stale=int(stale),
                removed=int(end and i == 0),
                unrelated=int(not (end and i == 1)),
            )
            trials.append(row)
        info.update({k: sum(r[k] for r in trials[-20:]) for k in TRIALS})
        info.update(min_gap=cap // 2 + 1, net=info["exact"] - info["removed"])
    metrics = scores(ordinary)
    return dict(
        a._IDENTITY,
        span=cap,
        retrieve=True,
        hours=1 + end,
        causal=metrics["long"]["nll"],
        first=3.0,
        rows=ordinary,
        metrics=metrics,
        constructed=constructed,
        trials=trials,
        domains=domains,
        promotion=True if end else None,
    )


def public(root, before, after):
    receipts = {}
    for n, packets in ((8954, before), (10882, after)):
        readers = {}
        for arm, packet in packets.items():
            dev = write(a.folder(root, arm) / f"dev-{n}.json", packet)
            ckpt = digest([arm, n])
            gate = packet["promotion"]
            readers[arm] = dict(
                checkpoint=ckpt,
                profile=dict(measured=100),
                blocked=None,
                reported_gate=gate,
                corpus=digest(n),
                evidence=digest([arm, n, "proof"]),
            )
            d = receipts[arm, n] = dict(
                arm=arm,
                step=n,
                width=65536,
                checkpoint=ckpt,
                reported_gate=gate,
                previous=8954,
                previous_checkpoint=digest([arm, 8954]),
                sidecars=dict(profile=digest(arm), replay=digest(["replay", arm]), development=dev),
                cumulative_trainer_gpu_hours=packet["hours"],
                development_nll=packet["causal"],
            )
            write(a.boundary.HERE / "evidence" / f"{arm}-{n}.json", d)
        implementation = digest(
            [
                a.file_hash(a.EVIDENCE.parent / k)
                for k in ("DESIGN.md", "__init__.py", "__main__.py")
            ]
        )
        doc = dict(
            version="cycle-four-window-gain-v1",
            split="development",
            seed=42,
            step=n,
            cap=65536,
            implementation=implementation,
            positions=a.boundary.positions(n),
            ticket=a.TICKET,
            readers=readers,
            results=a.windows.analyze(packets, 65536),
        )
        write(a.EVIDENCE / f"windows-{n}.json", doc)
    return receipts


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial = {arm: fixture(arm, False) for arm in ARMS}
        cls.final = {arm: fixture(arm, True) for arm in ARMS}
        cls.comparison = compare(cls.initial, cls.final)

    def test_same_documents_and_signs(self):
        result = self.comparison["constructed"]
        for k, expected in (("nll_4k", 0.125), ("nll_full", 0.25), ("gain", 0.125)):
            reader = result[k]["readers"]["F2"]
            self.assertEqual(reader["change"]["ci95"], [expected] * 2)
            self.assertEqual(reader["counts"]["all"]["improved"], 40)
            contrast = result[k]["contrasts"]["F2_vs_F1"]
            self.assertEqual(contrast["change"]["mean"], expected)
            self.assertEqual(contrast["end"]["mean"] - contrast["profile"]["mean"], expected)

    def test_joint_transitions_and_controls(self):
        x = self.comparison["revision"]
        self.assertEqual(x["profile_to_end"]["F2"]["english"], [[9, 1, 0], [2, 7, 0], [0, 1, 0]])
        self.assertEqual(x["profile_to_end"]["F2"]["chinese"], [[9, 1, 0], [1, 8, 0], [0, 1, 0]])
        self.assertEqual(
            x["latest"]["readers"]["F2"]["counts"]["all"], dict(improved=3, regressed=2, tied=35)
        )
        self.assertEqual(x["stale"]["readers"]["F2"]["change"]["mean"], -1 / 40)
        c = x["exact_controls"]["F2"]
        self.assertEqual(c["removed"]["all"], dict(profile=0, end=2, gained=2, lost=0))
        self.assertEqual(c["unrelated"]["all"]["lost"], 2)
        self.assertEqual(c["exact"]["chinese"]["end"], 20)
        self.assertEqual(c["net"]["all"], dict(profile=40, end=38))

    def test_direct_bootstrap(self):
        # Independently draw paired trial indices, without the frequency matrix.
        x = self.comparison["revision"]["latest"]["contrasts"]
        self.assertEqual(set(x), {"H1_vs_F2", "H2_vs_F2", "H2_vs_H1", "F2_vs_F1"})
        rng = np.random.Generator(np.random.PCG64(42))
        draws = np.zeros(10000)
        for is_en in (True, False):
            ids = rng.integers(20, size=(10000, 20))
            draws += (ids == 10).sum(1) + is_en * (ids == 11).sum(1) - (ids == 0).sum(1)
        expected = np.quantile(draws / 40, [0.025, 0.975])
        self.assertEqual(x["F2_vs_F1"]["change"]["ci95"], expected.tolist())
        self.assertEqual(x["H2_vs_F2"]["change"]["mean"], -3 / 40)

    def test_invalid_revision(self):
        bad = deepcopy(self.initial)
        bad["F1"]["trials"][0]["stale"] = 1
        with self.assertRaisesRegex(ValueError, "both targets"):
            compare(bad, self.final)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(a.boundary, "HERE", self.root / "boundary"))
        self.enterContext(patch.object(a, "EVIDENCE", self.root / "window_gain" / "evidence"))
        # Synthetic pins in place of public files. Never read measured development reports.
        for name in ("DESIGN.md", "__init__.py", "__main__.py"):
            write(a.EVIDENCE.parent / name, name)
        self.checked = self.enterContext(patch.object(a, "report"))

    def test_aggregate_output_and_hash_lock(self):
        self.checked.return_value = public(self.root, self.initial, self.final)
        result = a.evaluate(self.root, 10882)
        self.assertEqual(result["results"], self.comparison)
        self.assertEqual(result["updates"], 1928)
        output = json.dumps(result, allow_nan=False)
        self.assertNotIn(self.initial["F2"]["trials"][0]["source"], output)
        self.assertNotIn(str(self.root), output)
        with (a.folder(self.root, "H2") / "dev-10882.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "digest differs"):
            a.evaluate(self.root, 10882)

    def test_same_totals_changed_cases_and_missing_reader(self):
        changed = deepcopy(self.final)
        for report in changed.values():
            report["trials"][1]["source"] = digest("other")
        receipts = self.checked.return_value = public(self.root, self.initial, changed)
        with self.assertRaisesRegex(ValueError, "panel changed"):
            a.evaluate(self.root, 10882)
        del receipts["H2", 8954]
        with self.assertRaisesRegex(ValueError, "missing boundary"):
            a.evaluate(self.root, 10882)

    def test_changed_public_totals(self):
        self.checked.return_value = public(self.root, self.initial, self.final)
        path = a.EVIDENCE / "windows-8954.json"
        doc = json.loads(path.read_bytes())
        doc["results"]["injected"]["arms"]["F2"]["all"]["latest"] += 1
        write(path, doc)
        with self.assertRaisesRegex(ValueError, "totals"):
            a.evaluate(self.root, 10882)

    def test_largest_width_and_language_totals(self):
        p = fixture("H2", True, 524288)
        d = dict(
            width=524288,
            reported_gate=True,
            cumulative_trainer_gpu_hours=2,
            development_nll=p["causal"],
        )
        a._validate_scores(p, d)
        p["trials"][3]["gap"] = 262144
        p["domains"]["english"]["min_gap"] = 262144
        with self.assertRaisesRegex(ValueError, "gap"):
            a._validate_scores(p, d)
        p["domains"]["chinese"]["latest"] += 1
        with self.assertRaisesRegex(ValueError, "totals"):
            a._validate_scores(p, d)

    def test_scope(self):
        self.assertEqual(a.ENDS, {10882: 8954, 11394: 11002, 11650: 11514, 11778: 11770})
        with self.assertRaisesRegex(ValueError, "endpoint"):
            a.evaluate(self.root, 11400)
