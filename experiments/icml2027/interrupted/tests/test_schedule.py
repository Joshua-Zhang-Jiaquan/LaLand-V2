"""Generated schedules, openings and suffixes only."""

from collections import Counter
from hashlib import sha256
import json
import unittest

import numpy as np

from interrupted import schedule


PIN = "f96d7a5bb9794f148a55ecf2a1a351644f98d057925f09edd2154bb752ad4fe8"


def histories():
    # Every opening and suffix initially has a unique, disjoint alphabet.
    docs = tuple(np.full(16384, i, dtype="<u4") for i in range(240))
    for i, row in enumerate(docs):
        row[:12288] = i + 10000
    return docs


def direct(a, b):
    """Reference in token units, without byte views, masks or strides."""
    suffix = a[-256:].tolist()
    opening = b[:12288].tolist()
    windows = {tuple(suffix[i:i+32]) for i in range(225)}
    return any(tuple(opening[j:j+32]) in windows for j in range(12257))


class Assignments(unittest.TestCase):
    def test_pinned_plan(self):
        s, d, digest = schedule.plan()
        self.assertEqual(schedule.plan(), (s, d, digest))
        self.assertEqual(schedule.validate(s, d, digest), (s, d, digest))
        self.assertIs(type(s), tuple)
        self.assertIs(type(d), tuple)
        self.assertEqual((len(s), len(d)), (120, 120))
        payload = {"donors": d, "seed": 20270102, "splits": s}
        raw = json.dumps(payload, separators=(",", ":")).encode()
        self.assertEqual(sha256(raw).hexdigest(), PIN)
        self.assertEqual(digest, PIN)
        generator = np.random.Generator(np.random.PCG64(20270102))
        for domain in range(4):
            lo = 60 * domain
            order = generator.permutation(np.arange(lo//2, lo//2 + 30)).tolist()
            self.assertEqual([s[p] for p in order], [0] * 15 + [1] * 15)
            for side in (0, 1):
                recipients = {i for i in range(lo, lo+60) if s[i//2] == side}
                self.assertEqual(len(recipients), 30)
                counts = Counter()
                for i in recipients:
                    self.assertIs(type(s[i//2]), int)
                    row = d[i//2]
                    self.assertIs(type(row), tuple)
                    self.assertEqual((len(row), len(set(row))), (22, 22))
                    self.assertTrue(all(type(x) is int for x in row))
                    self.assertEqual(row, d[(i ^ 1)//2])
                    self.assertTrue(recipients.isdisjoint(row))
                    counts.update(row)
                self.assertEqual(counts, Counter({j: 22 for j in range(lo, lo+60)
                                                   if j not in recipients}))

    def test_mutations(self):
        s, d, digest = schedule.plan()
        for bad in (s[1:], list(s), (True,) + s[1:], (np.int64(s[0]),) + s[1:],
                    (2,) + s[1:], (1-s[0],) + s[1:], tuple(1-x for x in s)):
            with self.assertRaises(ValueError):
                schedule.validate(bad, d, digest)
        for bad in (d[:-1], list(d), (list(d[0]),) + d[1:], (d[0][1:],) + d[1:],
                    (d[0][::-1],) + d[1:], (d[1],) + d[1:]):
            with self.assertRaises(ValueError):
                schedule.validate(s, bad, digest)
        for word in (0, 1, 60, -1, 240, False, np.int32(d[0][0]), d[0][1]):
            with self.assertRaises(ValueError):
                schedule.validate(s, ((word,) + d[0][1:],) + d[1:], digest)
        with self.assertRaises(ValueError):
            schedule.validate(s, d, "0" * 64)


class Contamination(unittest.TestCase):
    def test_all_domains_offsets_and_reuse(self):
        docs = histories()
        split, donors, _ = schedule.plan()
        expected = []
        counts = Counter()
        # Each opening contains one unique 32-token sequence, alternating the
        # two legal extreme offsets. Each suffix uses just one such sequence.
        signatures = np.arange(30000, 30000+240*32, dtype="<u4").reshape(240, 32)
        for i, row in enumerate(docs):
            pos = (i % 2) * (12288-32)
            row[pos:pos+32] = signatures[i]
        for p, row in enumerate(donors):
            pair = set()
            for j in (0, 1):
                i = 2*p + j
                mode = i % 7
                if mode < 3:
                    source, kind = row[(i * 3) % 22], "donor"
                elif mode == 3:
                    source, kind = i, "own"
                elif mode == 4:
                    source, kind = i ^ 1, "mate"
                elif mode == 5:
                    source, kind = (i + 60) % 240, None
                else:
                    source = next(k for k in range(240) if k//60 == i//60
                                  and split[k//2] != split[p] and k not in row)
                    kind = None
                offset = i % 225
                docs[i][16128+offset:16160+offset] = signatures[source]
                if kind:
                    pair.add(kind)
                    counts[kind + "_overlap_histories"] += 1
            expected.append("donor" in pair)
            for kind in pair:
                counts[kind + "_overlap_pairs"] += 1
        for i in (0, 1, 17, 98, 121, 228, 239):
            row = donors[i // 2]
            self.assertEqual(any(direct(docs[i], docs[k]) for k in row), i % 7 < 3)
        for doc in docs:
            doc.setflags(write=False)
        flags, metrics = schedule.audit(docs)
        self.assertEqual(flags, tuple(expected))
        self.assertTrue(all(type(x) is bool for x in flags))
        self.assertTrue(all(type(x) is int for x in metrics.values()))
        self.assertEqual(metrics, dict(histories=240, pairs=120, duplicate_histories=0,
                                       duplicate_openings=0, duplicate_mate_pairs=0,
                                       duplicate_recipient_donor_pairs=0,
                                       duplicate_within_donor_pairs=0, **counts))

    def test_both_edges_and_no_join_or_suffix_as_filler(self):
        docs = histories()
        _, donors, _ = schedule.plan()
        a, b, c, d, e = donors[0][:5]
        seq = np.arange(70000, 70032, dtype="<u4")
        docs[0][-32:] = seq
        docs[a][12272:12288] = seq[:16]
        docs[b][:16] = seq[16:]
        docs[c][12257:12289] = seq
        docs[d][-32:] = seq
        docs[e][1:33] = seq
        docs[e][17] += 1
        docs[1][16127:16159] = seq
        self.assertFalse(any(direct(docs[0], docs[k]) for k in donors[0]))
        flags, _ = schedule.audit(docs)
        self.assertFalse(flags[0])
        docs[e][12256:12288] = seq
        flags, metrics = schedule.audit(docs)
        self.assertTrue(flags[0])
        self.assertTrue(direct(docs[0], docs[e]))
        self.assertFalse(direct(docs[1], docs[e]))
        self.assertGreaterEqual(metrics["donor_overlap_histories"], 1)

    def test_duplicate_openings_flagged_and_not_removed(self):
        docs = histories()
        _, donors, _ = schedule.plan()
        a, b = donors[0][:2]
        for i in (1, a, b):
            docs[i][:12288] = docs[0][:12288]
        flags, metrics = schedule.audit(docs)
        self.assertFalse(any(flags))
        self.assertEqual(metrics["duplicate_openings"], 3)
        self.assertEqual(metrics["duplicate_mate_pairs"], 1 + int(a//2 == b//2))
        self.assertEqual(metrics["duplicate_recipient_donor_pairs"],
                         1 + sum(bool(set(donors[p]) & {0, 1}) for p in {a//2, b//2}))
        self.assertEqual(metrics["duplicate_within_donor_pairs"],
                         sum(len(set(row) & {0, 1, a, b}) >= 2 for row in donors))
        self.assertEqual(metrics["histories"], 240)
        docs[b][:] = docs[0]
        with self.assertRaisesRegex(ValueError, "duplicate full"):
            schedule.audit(docs)

    def test_invalid_inputs(self):
        docs = histories()
        for bad in (list(docs), docs[1:], docs + (docs[0],)):
            with self.assertRaises(ValueError):
                schedule.audit(bad)
        row = docs[0]
        for bad in (row[:-1], row[:, None], row.astype(">u4"), row.astype(np.int32),
                    np.ma.array(row, mask=False), np.full_like(row, 248070)):
            with self.assertRaises(ValueError):
                schedule.audit((bad,) + docs[1:])
