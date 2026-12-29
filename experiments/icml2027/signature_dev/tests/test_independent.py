"""Fabricated scores and layouts. No loader, training state or reader is needed."""

from hashlib import sha256
from types import SimpleNamespace
import unittest

import numpy as np

from signature_dev import independent as replay


def features(x):
    return [x] + [0] * 15


def saved():
    return dict(
        tokens=3,
        use_both=1,
        changed_companion=0,
        addressed=1,
        native=dict(exact=0),
        mixed=dict(exact=1),
    )


class DecisionTest(unittest.TestCase):
    def test_integer_rules_and_padding(self):
        rows = [[bytes(features(i)).hex(), h, 4, 1] for i, h in enumerate((0, 4, 3, 4))]
        state = dict(
            weights=[0, 1] + [0] * 15,
            records=rows,
            threshold=dict(affine=1, lookup=[2, 3]),
        )
        decide = replay._decider(state)
        ids = [7, 8, 9, 10]
        # x=1 ties affine, x=2 ties lookup, x=4 is unseen.
        self.assertEqual([decide(features(j), ids) for j in range(5)], [0, 2, 1, 3, 1])
        ids[3] = -1
        bits = decide(features(3), ids)
        self.assertEqual(bits, 0)
        self.assertEqual(replay._score((bits, ids, 1, 0), saved(), ids[:3]), (0, 0, 0))
        with self.assertRaises(ValueError):
            replay._score((bits, ids, 0, 0), saved(), ids[:3])
        state["records"].append(rows[0])
        with self.assertRaises(ValueError):
            replay._decider(state)

    def test_a_copy_can_lose_a_correct_answer(self):
        packet = saved()
        packet.update(native={"exact": 1}, mixed={"exact": 0})
        ids = [7, 8, 9, 10]
        rows = [replay._score((b, ids, 1, 0), packet, ids[:3]) for b in range(4)]
        self.assertEqual(rows, [(0, 1, 1), (1, 0, 1), (2, 1, 0), (3, 0, 0)])
        with self.assertRaises(ValueError):
            replay._score((1, ids, 1, 0), packet, [7, 8, 0])

    def test_clean_incremental_reconstruction(self):
        seen = []

        def extend(chunk):
            seen.append(chunk.copy())
            index.size += len(chunk) // 16
            return index

        choice = SimpleNamespace(protected=(2, 0), lexical=(2, 1))
        index = SimpleNamespace(size=0, extend=extend, compare_routes=lambda: choice)
        x = np.arange(128, dtype=np.uint32)
        (visible, tokens, positions), changed = replay._pair(index, x[:64])
        np.testing.assert_array_equal(visible, x[48:64])
        np.testing.assert_array_equal(tokens, [x[32:48], x[:16]])
        np.testing.assert_array_equal(positions, [2, 0])
        self.assertEqual(changed, 1)
        replay._pair(index, x[:96])
        np.testing.assert_array_equal(seen[0], x[:64])
        np.testing.assert_array_equal(seen[1], x[64:96])
        with self.assertRaises(ValueError):
            replay._pair(index, x[:96])
        choice.protected = (2, 7)
        with self.assertRaises(ValueError):
            replay._pair(index, x)


class AggregateTest(unittest.TestCase):
    def test_order_switches_and_whole_document_resampling(self):
        linked = SimpleNamespace(LANGUAGES=("z", "a"), TASKS=("d", "c", "b", "a"))
        panel = SimpleNamespace(CONDITIONS=tuple("fedcba"), inputs=lambda *args: args)
        packet = dict(linked=[], single=[])
        stream, codes, lifetimes = [], [], []
        diffs = np.empty((8, 4), dtype=int)

        def fresh():
            lifetimes.append(0)

            def read(prefix):
                lifetimes[-1] += 1
                self.assertEqual(len(prefix), lifetimes[-1] * 32)
                return int(prefix[-1]), [7, 8, 9, 10], 1, 0

            return read

        for i in range(32):
            group = (5 * i + 1) % 8
            info = dict(domain=linked.LANGUAGES[group // 4], task=linked.TASKS[group % 4], id=i)
            tokens = np.zeros(544, dtype=int)
            annotations = []
            delta = (i * 11) % 29 - 13
            diffs[group, i // 8] = delta
            for j in range(16):
                cut = (j + 1) * 32
                code = (2 if delta > 0 else 1) if j < abs(delta) else 3
                tokens[cut - 1] = code
                tokens[cut : cut + 3] = [7, 8, 9]
                annotations.append({"answer": (cut, cut + 3)})
                codes.append(code)
            stream.append(("linked", (info, tokens, annotations)))
            packet["linked"].append(dict(info, answers=[saved() for _ in annotations]))
        for i in range(40):
            ids = [(i + j) % 4 for j in range(6)]
            prefixes = [np.full(32, x) for x in ids]
            stream.append(("single", (i, prefixes, [[7, 8, 9]] * 6)))
            packet["single"].append(dict(identity=i, scores={k: saved() for k in "abcdef"}))
            codes.extend(ids)

        result = replay._aggregate(stream, packet, linked, panel, fresh)
        self.assertEqual(lifetimes, [16] * 32 + [1] * 240)
        self.assertEqual(result["switch_sha256"], sha256(bytes(codes)).hexdigest())
        self.assertEqual(
            result["single"],
            dict(affine=120, lookup=120, affine_exact=120, lookup_exact=120, wins=60, losses=60),
        )
        self.assertEqual(result["linked"]["wins"], sum(max(x, 0) for x in diffs.ravel()))
        self.assertEqual(result["linked"]["losses"], sum(max(-x, 0) for x in diffs.ravel()))
        self.assertEqual(result["estimate"], diffs.sum() / 512)

        # Verify the shared group-major PCG64 stream by independent multiplicities.
        rng = np.random.default_rng(20261229)
        scores = np.zeros(10000, dtype=int)
        for doc in diffs:
            draws = rng.integers(0, 4, size=(10000, 4))
            for j in range(4):
                scores += (draws == j).sum(1) * doc[j]
        self.assertEqual(result["ci95"], np.percentile(scores / 512, [2.5, 97.5]).tolist())
