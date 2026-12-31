import hashlib
import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

from continuity import Stage, exposure, packets, releases, rows, spans


def row(task, width=65536):
    answers = []
    if task != "plain":
        for i in range(16):
            start = width - 2048 + 128 * i + 96
            answers.append([start, start + (1 if task == "math" else 4)])
    return dict(
        task=task, domain="en", members=[dict(take=width, source="en_example")],
        answers=answers, annotations=[dict(answer=span) for span in answers],
    )


class TestContinuity(unittest.TestCase):
    def test_per_token_oracle(self):
        rng = random.Random(42)
        for _ in range(30):
            lengths = [rng.randrange(1, 1500) for _ in range(rng.randrange(1, 10))]
            width = sum(lengths)
            if width < 256:
                continue
            for d in (0, 1, 256, 511, width):
                tokens = [j >= d for size in lengths for j in range(size)]
                got = exposure(lengths, width, d)
                self.assertEqual(got["plain_ce_tokens"], sum(tokens))
                self.assertEqual(got["final_256_ce_tokens"], sum(tokens[-256:]))
                self.assertEqual(got["rows_ending_with_continuation"],
                                 lengths[-1] >= 256 and all(tokens[-256:]))
                counts = [len(range(d + 256, size + 1, 256)) for size in lengths]
                self.assertEqual(got["disjoint_continuations"], sum(counts))
                self.assertEqual(got["members_with_continuation"], sum(map(bool, counts)))
                self.assertEqual(got["rows_with_continuation"], bool(sum(counts)))

    def test_exact_threshold_and_split_tail(self):
        self.assertEqual(exposure([4096], 4096, 4096)["plain_ce_tokens"], 0)
        self.assertEqual(exposure([4097], 4097, 4096)["plain_ce_tokens"], 1)
        self.assertEqual(exposure([4352], 4352, 4096)["rows_ending_with_continuation"], 1)
        x = exposure([4352, 128], 4480, 4096)
        self.assertEqual(x["final_256_ce_tokens"], 128)
        self.assertEqual(x["rows_ending_with_continuation"], 0)
        self.assertEqual(x["rows_with_continuation"], 1)

    def test_batch_and_cursor(self):
        stage = Stage(65536, 1, 1)
        batch = [row("plain") for _ in range(12)] + [row("span") for _ in range(4)]
        with self.assertRaises(ValueError):
            stage.summary(0)
        with self.assertRaises(ValueError):
            stage.add(2, batch)
        with self.assertRaises(ValueError):
            stage.add(1, [*batch[:-1], row("update")])
        stage.add(1, batch)
        r = stage.summary(1024)
        self.assertEqual(r["end_cursor"], 1024 + 16 * 65536)
        self.assertEqual(r["plain_ce_tokens"], 12 * 65536)
        self.assertEqual(r["synthetic_answer_ce_tokens"], 4 * 16 * 4)
        self.assertEqual(r["total_ce_tokens"], 12 * 65536 + 256)
        self.assertEqual(r["by_minimum_prior_tokens"]["16384"]["fraction_plain_ce"], 0.75)

    def test_malformed_rows(self):
        for sizes in ([0, 65536], [1, 65535], [65535], [65536.0]):
            item = row("plain")
            item["members"] = [dict(take=n, source="en_example") for n in sizes]
            with self.assertRaises(ValueError):
                spans(item, 65536)
        batch = [row("plain") for _ in range(12)] + [row("span") for _ in range(4)]
        batch[-1]["answers"][0][0] += 32
        with self.assertRaises(ValueError):
            Stage(65536, 1, 1).add(1, batch)

    def test_digest_and_count(self):
        raw = json.dumps([row("plain"), row("span")], indent=2).encode()
        info = dict(width=65536, count=2, rows=hashlib.sha256(raw).hexdigest())
        with patch("continuity.metadata", return_value=raw):
            self.assertEqual(len(list(rows(Path("."), info))), 2)
            for invalid in (dict(info, count=1), dict(info, count=3), dict(info, rows="bad")):
                with self.assertRaises(ValueError):
                    list(rows(Path("."), invalid))

    def test_published_denominators(self):
        report = json.loads(Path(__file__).parents[1].joinpath("exposure.json").read_bytes())
        prefix = report["realized_prefix"]
        plans = report["scheduled_including_prefix"]
        self.assertEqual(prefix["end_cursor"], 4_757_120_000)
        self.assertEqual(plans["524288"]["end_cursor"], 10**10)
        for record in [prefix, *plans.values()]:
            n, plain = record["width"], record["plain_rows"]
            self.assertEqual(plain, 12 * (record["last_step"] - record["first_step"] + 1))
            self.assertEqual(plain * n, record["plain_ce_tokens"])
            self.assertEqual(plain, 3 * record["synthetic_rows"])
            self.assertEqual(record["physical_positions"], n * (plain + record["synthetic_rows"]))
            previous = n * plain
            for d in (4096, 16384, 65536, 131072, 262144):
                stats = record["by_minimum_prior_tokens"][str(d)]
                tokens = stats["plain_ce_tokens"]
                self.assertLessEqual(tokens, previous if d < n else 0)
                previous = tokens
                self.assertEqual(stats["fraction_plain_ce"], tokens / (plain * n))
                final = stats["final_256_ce_tokens"]
                self.assertEqual(stats["fraction_final_256_ce"], final / (plain * 256))
                self.assertGreaterEqual(final, stats["rows_ending_with_continuation"] * 256)
                self.assertGreaterEqual(tokens, stats["disjoint_continuations"] * 256)

    def test_inventory_pin(self):
        self.assertEqual(len(list(packets())), 110)
        self.assertEqual(sum(b * width * count for _, width, b, count in packets()),
                         10**10 - 128 * 32 * 16384)
        with patch("continuity.packets", return_value=[]):
            with self.assertRaisesRegex(ValueError, "inventory"):
                releases(Path("."))
