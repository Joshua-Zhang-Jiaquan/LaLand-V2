"""Generated postings, comparisons and provenance. Standard library only."""

from dataclasses import astuple, replace
from hashlib import sha256
import random
from unittest import TestCase
from unittest.mock import Mock

from query_coverage import grade, search
from query_coverage.diagnostic import _encode
from query_multiprobe import online, summary, diagnostic
from query_multiprobe.tests.oracle import brute

POS = [[1.0] * 12 for _ in range(4)]
NEG = [[-1.0] * 12 for _ in range(4)]


def apply(codes, margins, scores):
    out = {}
    for name in online.DEPTH:
        idx = online.Index(name)
        for row in codes:
            idx.append(row)
        out[name] = idx.read(margins, lambda ids: [scores[i] for i in ids])
    return out


class Online(TestCase):
    def test_matches_exhaustive_sign_comparison(self):
        rng = random.Random(37)
        vectors = [[rng.choice((-3.0, -1.0, 0.0, 0.25, 1.0)) for _ in range(12)] for _ in range(4)]
        codes = []
        scores = []
        for n in (1, 2, 12, 73, 387, 1019, 1021):
            for _ in range(n - len(codes)):
                codes.append(
                    [
                        rng.randrange(4096) if rng.random() < 0.6 else rng.randrange(4088, 4096)
                        for _ in range(4)
                    ]
                )
                scores.append(rng.randrange(-4, 5))
            for query in (POS, vectors):
                for name, result in apply(codes, query, scores).items():
                    self.assertEqual(astuple(result), brute(name, codes, query, scores))

    def test_zero_sign_and_deterministic_tie_break(self):
        self.assertEqual(online.buckets("exact", [-0.0] * 12), (4095,))
        self.assertEqual(online.buckets("singles", [1.0] * 12), (4095, 4094, 4093, 4091))
        self.assertEqual(set(online.buckets("cube", [-1] * 12)), set(range(8)))
        values = [1.0] * 12
        values[8], values[3], values[10] = 0.06, -0.02, -0.01
        base = 4095 ^ 8 ^ 1024
        self.assertEqual(
            online.buckets("singles", values), (base, base ^ 1024, base ^ 8, base ^ 256)
        )

    def test_actual_full_probe_budget_and_no_extra_history_iteration(self):
        class Counted(dict):
            visits = 0

            def get(self, key, default=None):
                self.visits += 1
                return super().get(key, default)

            def __iter__(self):
                raise AssertionError("Scan instead of point queries")

            items = values = keys = __iter__

        for name, depth in online.DEPTH.items():
            idx = online.Index(name)
            for table in range(4):
                for mask in range(8):
                    code = [0] * 4
                    code[table] = 4095 ^ mask
                    for _ in range(20):
                        idx.append(code)
            self.assertTrue(all(len(row) <= depth for d in idx.tables for row in d.values()))
            idx.tables = tuple(Counted(d) for d in idx.tables)
            examined = []

            def score(ids):
                examined.extend(ids)
                return [0] * len(ids)

            read = idx.read(POS, score)
            self.assertEqual(sum(d.visits for d in idx.tables), 64 // depth)
            self.assertEqual((read.empty, read.entries, len(read.posted)), (0, 64, 64))
            self.assertEqual(len(examined), 64)
            self.assertEqual(tuple(examined), read.ranked)

    def test_repeated_buckets_fallback_and_no_early_eviction_on_query(self):
        for name, depth in online.DEPTH.items():
            idx = online.Index(name)
            for _ in range(200):
                idx.append([4095] * 4)
            score = lambda ids: [0] * len(ids)
            changed = idx.read(NEG, score)
            self.assertEqual(
                (changed.ranked, changed.entries, changed.empty), ((198, 199), 0, 64 // depth)
            )
            read = idx.read(POS, score)
            self.assertEqual(read.entries, 4 * depth)
            self.assertEqual(read.ranked, tuple(range(200 - depth, 200)))
            self.assertEqual(idx.read(POS, score), read)
            idx.append([4095] * 4)
            self.assertEqual(idx.read(POS, score).ranked, tuple(range(201 - depth, 201)))

    def test_invalid_query_and_posting(self):
        idx = online.Index("singles")
        for code in ([0] * 3, [True] * 4, [-1] * 4, [4096] * 4):
            with self.assertRaises(ValueError):
                idx.append(code)
        self.assertEqual(idx.count, 0)
        idx.append([4010] * 4)
        with self.assertRaises(ValueError):
            idx.read([[float("nan")] * 12] * 4, lambda ids: [])
        with self.assertRaises(ValueError):
            idx.read(POS, lambda ids: [])


def trial():
    partial, full = {}, {}
    for key, n, x in (
        ("first", 7, False),
        ("common", 7, True),
        ("next", 9, True),
        ("edited", 9, False),
    ):
        codes = [[4094] * 4] + [[0] * 4 for _ in range(n - 1)]
        scores = list(range(n, 0, -1))
        partial[key] = apply(codes, POS if x else NEG, scores)
        full[key] = search.rank(scores, tuple(zip(*codes)), [4095 if x else 0] * 4)
    return partial, full


class Summary(TestCase):
    def test_overlap_counts_and_control(self):
        reads, refs = trial()
        event = summary.event(reads, refs, 0)
        cases = {k: [event] * 20 for k in grade.LANGUAGES}
        result = summary.summarize(cases)
        total = result["overall"]
        self.assertEqual(total["queries"], 40)
        row = total["reads"]["next"]["singles"]
        self.assertEqual(row["work_totals"]["bucket_probes"], 40 * 16)
        self.assertEqual(row["work_totals"]["posting_entries"], 40 * 4)
        self.assertEqual(row["work_totals"]["fallback_ids"], 40)
        self.assertEqual(row["vs_exact"]["selected_shared_histogram"]["1"], 40)
        self.assertEqual(row["vs_exact"]["evidence"]["selected"]["gains"], 40)
        self.assertEqual(row["vs_full"]["evidence"]["selected"]["both"], 40)
        self.assertEqual(total["changes"]["next_to_edited"]["cube"]["selected"]["losses"], 40)
        self.assertEqual(total["changes"]["common_to_next"]["singles"]["selected"]["both"], 40)
        cases["english"] = cases["english"][:-1]
        with self.assertRaises(ValueError):
            summary.summarize(cases)

    def test_corrupt_route_or_binding(self):
        for name in online.DEPTH:
            data, ref = trial()
            entry = data["next"][name]
            data["next"][name] = replace(entry, ranked=entry.ranked[::-1])
            with self.assertRaises(ValueError):
                summary.event(data, ref, 0)
            data["next"][name] = replace(entry, entries=65)
            with self.assertRaises(ValueError):
                summary.event(data, ref, 0)
        with self.assertRaises(ValueError):
            summary.event(*trial(), 128)

    def test_explicit_prior_replay_digest(self):
        _, refs = trial()
        old = grade.event(tuple(refs[k] for k in ("first", "next", "edited")), 0)
        events = {k: [old] * 20 for k in grade.LANGUAGES}
        gpu = {k: dict.fromkeys(grade.FIELDS, 0) for k in grade.LANGUAGES}
        counts, replayed = grade.summarize(events, gpu)
        provenance = dict(example=True)
        previous = dict(version="query-timing-dev-v1", primary="selected", **provenance, **replayed)
        previous_pin = sha256(_encode(previous)).hexdigest()
        prior = dict(
            version="query-coverage-dev-v1",
            primary="native_outcome_by_full_rank",
            query_replay_sha256=previous_pin,
            **provenance,
            **counts,
        )
        path = Mock()
        path.is_file.return_value = True
        path.is_symlink.return_value = False
        for key in (previous_pin, None, "0" * 64):
            payload = _encode(dict(prior, verified_prior_sha256=key))
            path.stat.return_value.st_size = len(payload)
            path.read_bytes.return_value = payload
            args = (provenance, events, gpu, path, sha256(payload).hexdigest())
            if key == "0" * 64:
                with self.assertRaises(ValueError):
                    diagnostic.prior(*args)
            else:
                self.assertEqual(diagnostic.prior(*args)["query_replay_sha256"], previous_pin)
