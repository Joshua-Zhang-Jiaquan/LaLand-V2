from unittest import TestCase, mock

import numpy as np
import torch

from adaptive_postings import oracle, training
from adaptive_postings.lookup import lookup
from architecture import lexical
from architecture.archive import Pages
from one_index.lookup import History


def cases():
    # Hide the oldest early-bigram record from all 32 unigram slots by
    # overwriting each token twice in reverse order on later pages.
    x = torch.arange(320, dtype=torch.int32).reshape(1, 20, 16).repeat(4, 1, 1) + 3000
    x[:, 15] = torch.arange(1, 17)
    x[:, 1, :8] = torch.arange(1, 9)
    x[:, 3:5, :8] = torch.arange(8, 0, -1)
    x[1:, 2, :4] = torch.arange(13, 17)
    # First row bypasses, second attempts and fails, third and fourth
    # redirect. Two equally good targets in row four force a recency tie.
    x[2:, 6, -8:] = x[2:, 2, -8:]
    x[3, 8, -8:] = x[3, 2, -8:]
    return x


def segment(x, cuts, fn=lookup):
    parts = []
    flags = []
    prior = ids = None
    start = 0
    for stop in cuts:
        new = x[:, start:stop]
        ids = Pages.append(ids, new)
        info = {}
        out, prior = fn(
            new, torch.arange(start, stop, 2), start, prior, ids, len(x), diagnostics=info
        )
        parts.append(out)
        flags.append(info)
        start = stop
    return torch.cat(parts, 1), prior, ids, flags


class TestAdaptive(TestCase):
    def test_mixed_branch_controls_and_probes(self):
        x = cases()
        calls = []
        gathers = []
        read = History.read
        fetch = Pages.fetch

        def remember(obj, keys, pos, count, recent=None):
            calls.append((keys.shape[-1], count))
            return read(obj, keys, pos, count, recent)

        def observe(obj, indices):
            gathers.append(indices.shape[-1])
            return fetch(obj, indices)

        with (
            mock.patch.object(History, "read", remember),
            mock.patch.object(Pages, "fetch", observe),
        ):
            ranks, _, _, (info,) = segment(x, [20])
        self.assertEqual(calls, [(23, 2), (8, 2)])
        self.assertEqual(gathers, [1, 46, 2, 16])
        meter = info["lexical"]
        for key, slots in dict(
            posting_probes=62,
            additional_id_slots=2,
            archive_gather_bytes=65 * 16 * 4,
            ordered_segment_searches=31,
            token_comparisons=62 * 16**2,
            adjacent_pair_checks=62 * 15**2,
            trigram_comparisons=18 * 14**2,
            novel_pair_comparisons=15**2,
            distinct_trigram_comparisons=2 * 14**2,
        ).items():
            self.assertEqual(meter[key], 40 * slots)
        self.assertEqual(info["attempted"][:, 8].tolist(), [False, True, True, True])
        self.assertEqual(info["failed"][:, 8].tolist(), [False, True, False, False])
        self.assertEqual(info["first_pass"][:, 8].tolist(), [[4, 3], [2, 4], [2, 4], [2, 4]])
        self.assertEqual(ranks[:, 8, :2].tolist(), [[1, 4], [2, 4], [2, 6], [2, 8]])
        native = segment(x, [20], lexical.lookup)[0]
        self.assertEqual(native[:, 8, :2].tolist(), [[1, 4], [1, 2], [1, 2], [1, 2]])
        self.assertTrue(torch.equal(native[info["bypassed"]], ranks[info["bypassed"]]))
        self.assertTrue(torch.equal(info["redirected"], info["attempted"] & ~info["failed"]))

    def test_reference_and_causal_isolation(self):
        x = cases()
        g = torch.Generator().manual_seed(419)
        random = torch.randint(248070, (4, 72, 16), dtype=torch.int32, generator=g)
        random[0] %= 5
        random[1] %= 13
        random[2, ::3] = 0
        random[3, 1] = torch.arange(248054, 248070)
        random[3, 9] = random[3, 1]
        for t in (x, random):
            ranks, _, _, (info,) = segment(t, [t.size(1)])
            native = segment(t, [t.size(1)], lexical.lookup)[0]
            self.assertTrue(torch.equal(ranks[info["bypassed"]], native[info["bypassed"]]))
            for i, batch in enumerate(t):
                for j in range(t.size(1) // 2):
                    expected = oracle.trace(batch[: 2 * j].numpy())
                    self.assertEqual(expected.ranking, tuple(ranks[i, j].tolist()))
                    self.assertEqual(expected.first_pass, tuple(info["first_pass"][i, j].tolist()))
                    self.assertEqual(expected.attempted, bool(info["attempted"][i, j]))
                    self.assertEqual(expected.redirected, bool(info["redirected"][i, j]))
                    actual = [p for p in ranks[i, j].tolist() if p >= 0]
                    self.assertEqual(len(set(actual)), len(actual))
                    self.assertTrue(all(p < 2 * j - 1 for p in actual))
            changed = t.clone()
            changed[:, 16:] = t[:, 2:3]
            alternate, _, _, (flags,) = segment(changed, [t.size(1)])
            self.assertTrue(torch.equal(alternate[:, :9], ranks[:, :9]))
            for key in ("first_pass", "attempted", "redirected"):
                self.assertTrue(torch.equal(flags[key][:, :9], info[key][:, :9]))

    def test_segmented_read_replay_and_collision(self):
        x = cases()
        # A novel pair can hit the query's (0,0) bucket. The prior must
        # independently skip the query page on this residual read as well.
        x[2, 15, :2] = 0
        x[2, 2, -2:] = torch.tensor([104729, 1000003 % (1 << 18)])
        x[2, 6, -2:] = x[2, 2, -2:]
        expected, table, _, _ = segment(x, [20])
        result, actual, _, info = segment(x, [2, 12, 16, 20])
        self.assertTrue(torch.equal(actual, table))
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual(info[-1]["lexical"]["prior_posting_reads"], 2 * 4 * 4 * 31 + 4 * 2 * 62)
        del actual, table
        _, table, ids, _ = segment(x, [12, 16])
        prior = table.clone()
        self.assertEqual(len(ids.chunks), 2)
        for _ in range(2):
            info = {}
            ranked, same = lookup(None, torch.tensor([16]), 16, table, ids, 4, diagnostics=info)
            self.assertIs(same, table)
            self.assertTrue(torch.equal(table, prior))
            self.assertTrue(torch.equal(ranked[:, 0], expected[:, 8]))
            self.assertEqual(info["lexical"]["archive_gather_bytes"], 4 * 65 * 16 * 4 * 2)
            self.assertEqual(info["lexical"]["prior_probe_words"], 4 * 62)
            self.assertEqual(info["lexical"]["collision_checks_at_boundary"], 4 * 8 * 15)
            self.assertEqual(info["lexical"]["ordered_segment_searches"], 0)
            self.assertEqual(info["lexical"]["index_snapshot_bytes"], 0)
        new = x[:, :16]
        args = (new, torch.arange(0, 16, 2), 0, None, Pages((new,)), 4)
        for fn in (lookup, lexical.lookup):
            rank, written = fn(*args, skip=True)
            self.assertIsNone(rank)
            self.assertTrue(torch.equal(written, prior))

    def test_collision_without_exact_match_and_fallback(self):
        x = cases()[:1].clone()
        x[:, 15] = torch.arange(1000, 1016)
        x[:, 15, :2] = 0
        x[:, 9, :2] = torch.tensor([104729, 1000003 % (1 << 18)])
        ranks = segment(x, [20])[0]
        self.assertEqual(ranks[0, 8].tolist(), [14, 13] + [-1] * 60)
        self.assertTrue(torch.equal(ranks, segment(x, [20], lexical.lookup)[0]))
        self.assertEqual(oracle.select(np.zeros((1, 16), dtype=np.uint32)), (-1, -1))
        self.assertEqual(oracle.select(np.zeros((2, 16), dtype=np.uint32)), (0, -1))
        empty, carry = lookup(None, torch.tensor([0]), 0, None, None, 1)
        self.assertTrue((empty == -1).all())
        self.assertIsNone(carry)
        with self.assertRaises(ValueError):
            oracle.select(np.zeros((4, 16), dtype=np.float32))
        with self.assertRaises(ValueError):
            training.decide(x, torch.tensor([3]))

    def test_boundaries_on_the_gate_and_replacement(self):
        x = torch.arange(320, dtype=torch.int32).reshape(1, 20, 16).repeat(5, 1, 1) + 3000
        x[:, 15] = torch.arange(1, 17)
        x[0, 2, :3] = torch.arange(14, 17)  # F = 1
        x[1, 2, 2:] = torch.arange(3, 17)  # only one eligible anchor trigram
        x[2, 2:4, :4] = torch.arange(13, 17)  # F = S = 2
        x[3:, 2, :5] = torch.arange(12, 17)
        x[3:, 3, :4] = torch.arange(13, 17)
        x[3, 6, -4:] = x[3, 2, -4:]  # R = S = 2
        x[4, 6, -5:] = x[4, 2, -5:]  # R = F = 3 > S
        info = {}
        original, reduced, final = training.decide(x, torch.tensor([16]), info)
        self.assertEqual(info["attempted"].flatten().tolist(), [False, False, False, True, True])
        self.assertEqual(info["redirected"].flatten().tolist(), [False] * 4 + [True])
        self.assertTrue(torch.equal(original[:3], final[:3]))
        self.assertTrue(torch.equal(reduced[3], final[3]))
        self.assertEqual(final[4, 0].tolist(), [2, 6])

    def test_training_counts_do_not_classify_restoration_as_redirect(self):
        rows = [
            dict(
                task="related",
                answers=[[256, 260]],
                annotations=[dict(answer=[256, 260], evidence=[32, 128 if i == 3 else 96])],
            )
            for i in range(4)
        ]
        with mock.patch.multiple(training.frozen, _LINKED=4, _QUERIES=1):
            result = training.measure(rows, cases().numpy().reshape(4, -1), size=2)
        r = result["all_queries"]["related"]
        self.assertEqual(result["first_query"]["related"], r)
        self.assertEqual([r[k] for k in ("bypassed", "failed", "redirected")], [1, 1, 2])
        self.assertEqual([r[k] for k in ("restored", "changed", "changed_set")], [1, 3, 3])
        self.assertEqual(r["conditional_all_required_top2"], 2)
        self.assertEqual(r["final_over_direct"], 2)
        self.assertEqual(r["failed_changed"], 1)
        self.assertEqual(r["redirected_changed"], 2)
        baseline = {
            scope: {t: dict(queries=4 if t == "related" else 0) for t in tasks}
            for scope, tasks in result.items()
        }
        training.verify(result, baseline)
        # Ordered-pair changes need not imply set changes.
        changed = training.classify((7, 3), (3, 7), (3, 7), True, False)
        self.assertEqual(changed["failed_reordered_only"], 1)
        self.assertEqual(changed["failed_changed_set"], 0)

    def test_full_native_capacity_at_final_boundary(self):
        # The newest two proposals for each pair precede two newer isolated
        # occurrences of every token. All 62 nominations are distinct.
        end = lexical.MAX_PAGES - 2
        query = torch.arange(248054, 248070, dtype=torch.int32)
        prefix = torch.full((1, end, 16), 99, dtype=torch.int32)
        x = prefix[:, -64:]
        x[0, :30, :2] = query.unfold(0, 2, 1).repeat_interleave(2, 0)
        x[0, 30:62, 0] = query.repeat_interleave(2)
        x[0, 63] = query
        # All earlier pages contain only the filler symbol, which is already
        # represented at least three times in the last 64 pages.
        _, prior = lexical.lookup(x, torch.arange(0, 64, 2), 0, None, Pages((x,)), 1, skip=True)
        prior[prior >= 0] += end - 64
        args = (None, torch.tensor([end]), end, prior, Pages((prefix,)), 1)
        actual = lookup(*args)[0]
        self.assertTrue(torch.equal(actual, lexical.lookup(*args)[0]))
        self.assertEqual(set(actual.flatten().tolist()), set(range(end - 64, end - 2)))
        self.assertEqual(tuple(actual.flatten().tolist()), oracle.trace(prefix[0].numpy()).ranking)
