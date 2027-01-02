"""Generated controls for fixed, revised and rotated secondary search keys."""

from hashlib import sha256
import unittest
import numpy as np

from sketch_clock.tests.generated import fixture
from sketch_trial.addresses import N
from sketch_trial.evaluate import evaluate
from sketch_intervention import counts, crop, key_table, placebo, run, SMALL


class AddressControl(unittest.TestCase):
    def test_single_bit_rotation_and_wrap(self):
        origin = np.zeros(64, np.uint64)
        revised = np.array([1 << i for i in range(64)], np.uint64)
        rotated = placebo(origin, revised)
        table = key_table(revised)
        for bit in range(64):
            block, offset = divmod((bit - 8) % 64, 16)
            wanted = np.zeros(4, np.uint16)
            if offset < 12:
                wanted[block] = 1 << offset
                expect = (8 + 16 * block + (offset + 5) % 12) % 64
            else:
                expect = bit
            np.testing.assert_array_equal(table[bit], wanted)
            self.assertEqual(int(rotated[bit]), 1 << expect)

    def test_codes_on_nonzero_base(self):
        rng = np.random.default_rng(2528)
        x = rng.bit_generator.random_raw(176)[::2]
        y = rng.bit_generator.random_raw(176)[::2]
        z = placebo(x, y)
        for array in (x, y, z):
            reference = [[(((int(k) >> 8) | (int(k) << 56)) >> offset) & 4095
                          for offset in (0, 16, 32, 48)] for k in array]
            np.testing.assert_array_equal(key_table(array), reference)
        self.assertEqual([int(a).bit_count() for a in x ^ y],
                         [int(a).bit_count() for a in x ^ z])
        np.testing.assert_array_equal(placebo(x, x), x)
        np.testing.assert_array_equal(placebo(x, ~x), ~x)
        with self.assertRaises(ValueError):
            placebo(x, y[1:])

    def test_reordered_crop(self):
        words, _, trace, _, _, lp = fixture()
        w, r = crop(words, trace)
        np.testing.assert_array_equal(w, words[-SMALL:])
        self.assertEqual(r["fingerprint"], sha256(w.astype("<u4").tobytes()).hexdigest())
        for field in ("pred", "entropy", "target", "y", "top_id", "top_lp"):
            self.assertIs(trace[field], r[field])
        for i in (0, 47, 49, N - 1):
            visible = list(dict.fromkeys(w[:SMALL - N + i]))
            n = int(r["nknown"][i])
            self.assertEqual(n, len(visible))
            np.testing.assert_array_equal(r["words"][:n], visible)
            np.testing.assert_array_equal(r["dictionary"][i, :n], lp[i, visible].astype(np.float32))
            self.assertTrue(np.isnan(r["dictionary"][i, n:]).all())
        # An inaccessible score never enters the crop, even if it contains a finite value.
        at = trace["nknown"][0]
        trace["dictionary"][0, at:] = -30.
        _, updated = crop(words, trace)
        np.testing.assert_array_equal(r["dictionary"], updated["dictionary"])

    def test_replay(self):
        args = fixture()[:5]
        primary, audit = evaluate(*args)
        loss, hits, flags, row = run(*args, primary)
        self.assertEqual(row["code_changes"], audit["changed_addresses"])
        self.assertEqual(set(loss), set("L S FF FR RF RR PF PR L4 S4 F4 R4".split()))
        self.assertEqual(set(hits), set(loss))
        self.assertEqual(row["posting_changes"], int(flags["postings"].sum()))
        self.assertEqual(row["key_changes"], int(flags["changed"].sum()))
        self.assertGreater(row["key_changes"], 0)
        self.assertGreater(row["posting_changes"], 0)
        self.assertLessEqual(row["candidate_changes"], row["posting_changes"])
        words = args[0]
        for i in range(N):
            y = words[-N+i]
            recent = y in words[-SMALL:-N+i]
            before = y in words[:-SMALL]
            self.assertEqual(flags["recent"][i], recent)
            self.assertEqual(flags["early"][i], before and not recent)
            self.assertEqual(flags["unseen"][i], not (before or recent))
        result = counts([row] * 64)
        self.assertEqual(result["targets"], 16384)
        self.assertEqual(result["code_changes"], 64 * row["code_changes"])
        with self.assertRaises(ValueError):
            counts([row] * 63)

    def test_early_only_and_secondary_outputs(self):
        from sketch_clock.tests.generated import trace
        from sketch_decomposition import summarize
        words, states, _, t, weights, lp = fixture()
        # Force two early-only tokens, one repeated on the very next target.
        words[21] = words[-N] = words[-N+1] = 95
        words[41] = words[-N+3] = 94
        r = trace(words, lp)
        primary, _ = evaluate(words, states, r, t, weights)
        loss, hit, masks, audit = run(words, states, r, t, weights, primary)
        self.assertTrue(masks["early"][0] and masks["early"][3])
        self.assertTrue(masks["recent"][1] and not masks["early"][1])
        def repeat(x):
            return {k: np.tile(v, (64, 1)) for k, v in x.items()}
        # Every example is the same within each domain. This verifies schema
        # compatibility, but correctly cannot pass either inferential check.
        out = summarize(repeat(loss), repeat(hit), repeat(masks))
        self.assertEqual(out["checks"], dict(address=False, distant_lookup=False))
        self.assertEqual(len(out["effects"]), 13)
        self.assertEqual(out["targets"], 64 * audit["targets"])
        self.assertAlmostEqual(out["effects"][11]["mean"],
                               ((loss["R4"] - loss["RR"]) * masks["early"]).mean())
