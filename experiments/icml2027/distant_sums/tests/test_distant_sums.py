import itertools
import unittest
from copy import deepcopy

import numpy as np

from distant_sums.metrics import MODES, contrast, grade, summarize
from distant_sums.panel import DIGITS, LANGUAGES, SPANS, family, fingerprint


def inputs(span=16384, lang="english", i=0):
    return family(np.arange(span, dtype=np.int32) % 983, span, lang, i)


def oracle(item, ignore=None):
    rows = []
    for i in range(4):
        row = {}
        for key in MODES:
            pos = (
                [-1, -1]
                if key in ("sparse_off", "memory_off")
                else [x // 16 for x in item.positions]
            )
            target = item.labels[i if ignore is None else i & ignore]
            logits = [-8.0] * 10
            logits[DIGITS.index(target[0])] = -0.1
            row[key] = dict(pages=pos, digits=logits, generated=list(target))
        rows.append(row)
    return rows


class Cases(unittest.TestCase):
    def test_exact_factorial_design(self):
        for span in SPANS:
            for lang in LANGUAGES:
                f = inputs(span, lang, 11)
                x, y = f.positions
                self.assertGreater(span - 48 - max(x, y) - 16, span // 2)
                self.assertEqual(x % 128, 0)
                self.assertEqual(y % 128, 0)
                self.assertEqual(f.prefixes.shape, (4, span - 32))
                self.assertEqual(
                    set(np.flatnonzero(np.ptp(f.prefixes, axis=0))), {x + 10, y + 10}
                )
                self.assertEqual(len({ans[0] for ans in f.labels}), 4)
                self.assertEqual(len({ans[1:] for ans in f.labels}), 1)
                for prefix, label in zip(f.prefixes, f.labels):

                    def numeral(d):
                        return int("".join(str(DIGITS.index(int(i))) for i in d))

                    self.assertEqual(
                        numeral(prefix[x + 10 : x + 13])
                        + numeral(prefix[y + 10 : y + 13]),
                        numeral(label),
                    )
                    for pos in (x, y, span - 48):
                        self.assertNotIn(label[0], prefix[pos : pos + 16])
                self.assertFalse(f.prefixes.flags.writeable)

    def test_balance_identity_and_order(self):
        for lang in LANGUAGES:
            items = [inputs(lang=lang, i=i) for i in range(20)]
            self.assertEqual(len({f.pin() for f in items}), 20)
            self.assertEqual(sum(f.carry for f in items), 10)
            self.assertEqual(sum(f.positions[0] > f.positions[1] for f in items), 10)
            self.assertEqual(items[2].pin(), inputs(lang=lang, i=2).pin())
        self.assertNotEqual(inputs().pin(), inputs(lang="chinese").pin())

    def test_reject_bad_input(self):
        for args in [(4096, "english", 1), (16384, "english", 20), (16384, "other", 1)]:
            with self.assertRaises(ValueError):
                inputs(*args)
        with self.assertRaises(ValueError):
            family(np.zeros(40, dtype=int), 16384, "english", 1)

    def test_symmetric_margins(self):
        f = inputs()
        out = grade(f, oracle(f))["live"]
        self.assertEqual(
            (out["first"], out["exact"], out["joint"], out["choice"]), (4, 4, 1, 4)
        )
        self.assertAlmostEqual(out["x_margin"], 7.9)
        self.assertAlmostEqual(out["y_margin"], 7.9)
        for bit, name in enumerate(("x_margin", "y_margin")):
            result = grade(f, oracle(f, 1 << bit))["live"]
            self.assertEqual(result[name], 0)
            self.assertEqual(result["joint"], 0)
            self.assertEqual(result["exact"], 2)

    def test_no_information_and_ties(self):
        f = inputs()
        out = grade(f, oracle(f, 0))["live"]
        self.assertEqual((out["exact"], out["choice"], out["joint_choice"]), (1, 1, 0))
        tied = oracle(f, 0)
        for r in tied:
            r["live"]["digits"] = [-6.0] * 10
        out = grade(f, tied)["live"]
        self.assertEqual(out["choice"], 1)
        self.assertEqual(out["joint_choice"], 0)

    def test_detect_corrupt_measurements(self):
        f = inputs()
        for k, v in [
            ("digits", [float("nan")] * 10),
            ("generated", [0, 1]),
            ("pages", [-1, -1]),
            ("pages", [5, 5]),
            ("pages", [1024, 1]),
        ]:
            rows = oracle(f)
            rows[1]["feedback_off"][k] = v
            with self.assertRaises(ValueError):
                grade(f, rows)
        with self.assertRaises(ValueError):
            grade(f, oracle(f)[:-1])

    def test_balanced_replay(self):
        rows, constant = [], []
        for lang, i in itertools.product(LANGUAGES, range(20)):
            f = inputs(lang=lang, i=i)
            for dest, mask in ((rows, None), (constant, 0)):
                dest.append(
                    dict(
                        language=lang,
                        index=i,
                        pin=f.pin(),
                        score=grade(f, oracle(f, mask)),
                    )
                )
        pin = fingerprint([r["pin"] for r in rows])
        report = summarize(rows, pin)
        self.assertEqual(report["results"]["all"]["live"]["exact"], 160)
        self.assertEqual(
            contrast(rows, constant)["exact"], dict(gain=0.75, interval=[0.75, 0.75])
        )
        self.assertEqual(contrast(rows, rows, "feedback_off")["choice"]["gain"], 0)
        with self.assertRaises(ValueError):
            contrast(rows, constant[::-1])
        with self.assertRaises(ValueError):
            contrast(rows, deepcopy(rows), "feedback_off")
        with self.assertRaises(ValueError):
            summarize(rows[:-1], pin)
        with self.assertRaises(ValueError):
            summarize(rows, "0" * 64)


class Smoke(unittest.TestCase):
    def test_real_model_parity(self):
        import torch
        from cycle_four.model import make
        from distant_sums.reader import decode

        torch.manual_seed(42)
        m = make("F2", "tiny").eval()
        with torch.inference_mode():
            state = m.commit(torch.randint(m.cfg.text_vocab, (1, 96)))
            live = decode(m, state, "live")
            logits, y, pages, _ = m.predict(state, seed=42)
            self.assertEqual(live["generated"], y[0, :3].tolist())
            self.assertEqual(live["pages"], pages[0].tolist())
            self.assertEqual(
                live["digits"], logits.log_softmax(-1)[0, list(DIGITS)].tolist()
            )
            for mode in MODES:
                self.assertEqual(len(decode(m, state, mode)["digits"]), 10)
            self.assertEqual(live, decode(m, state, "live"))
