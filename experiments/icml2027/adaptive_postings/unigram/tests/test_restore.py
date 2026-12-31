from unittest import TestCase, mock

import torch

from adaptive_postings import reader as prior_reader
from adaptive_postings.tests import test_lookup as prior_lookup
from adaptive_postings.tests import test_reader as prior_tests
from adaptive_postings.unigram import reader, text, training
from adaptive_postings.unigram.lookup import _mixed, lookup
from architecture import lexical
from architecture.archive import Pages
from confirmation_training.binding import bind
from one_index import lookup as original
from one_index import oracle


def examples():
    # An old page has every other query token. Two more recent records hide
    # all of its unigrams without matching any adjacent query pair.
    x = torch.arange(320, dtype=torch.int32).reshape(1, 20, 16).repeat(4, 1, 1) + 3000
    x[:, 15] = torch.arange(1, 17)
    x[:, 1, :8] = torch.arange(1, 17, 2)
    x[:, 3, :4] = torch.arange(1, 9, 2)
    x[:, 4, :4] = torch.arange(9, 17, 2)
    x[1:, 2, :4] = torch.arange(13, 17)
    x[2:, 6, -8:] = x[2:, 2, -8:]
    x[3, 8, -8:] = x[3, 2, -8:]
    return x


class TestMixed(TestCase):
    def test_both_sources_and_rank_zero_exclusion(self):
        # Compare the 16-lane request against an intentionally over-budget
        # reference that obtains both alternatives at each cut.
        g = torch.Generator().manual_seed(91)
        x = torch.randint(9, (2, 48, 16), dtype=torch.int32, generator=g)
        x[1] *= 19207
        x[0, ::5] = 0
        prior = None
        start = 0
        for stop in (12, 36, 48, 48):
            new = x[:, start:stop] if stop > start else None
            h = original.History(new, start, prior)
            pos = torch.arange(start, stop, 2) if new is not None else torch.tensor([start])
            q = x.index_select(1, (pos - 1).clamp_min(0))
            codes = lexical._buckets(q)
            units, pairs = codes[..., :16], codes[..., 16:]
            first = h.read(units, pos, 1)
            expected_units = h.read(units, pos, 2)[..., 1::2]
            # Half the pair keys are on the visible page. Even a hash-only
            # collision must exclude that page at the segment boundary.
            residual = pairs[..., :8].clone()
            residual[..., 4:] = lexical._buckets(x[:, : len(pos)])[..., -4:]
            expected_pairs = h.read(residual, pos, 2, recent=pairs)
            mask = (torch.arange(len(pos))[None, :] + torch.arange(2)[:, None]) % 2 == 0
            for use_pair in (mask, ~mask):
                actual = _mixed(h, pos, units, first, pairs, use_pair, residual)
                expected = torch.where(use_pair[..., None], expected_pairs, expected_units)
                self.assertTrue(torch.equal(actual, expected))
            prior = h.write()
            start = stop

    def test_matched_provisional_pair_and_rank(self):
        g = torch.Generator().manual_seed(16)
        random = torch.randint(248070, (3, 48, 16), dtype=torch.int32, generator=g)
        random[0] %= 5
        random[1] %= 32
        random[2, 4::7] = 0
        for x in (examples(), random):
            n = x.size(1)
            native = prior_lookup.segment(x, [n], lexical.lookup)[0]
            legacy, _, _, (old,) = prior_lookup.segment(x, [n], original.lookup)
            actual, table, _, (info,) = prior_lookup.segment(x, [n], lookup)
            self.assertTrue(torch.equal(old["first_pass"], info["first_pass"]))
            self.assertTrue(torch.equal(old["redirected"], info["redirected"]))
            self.assertTrue(
                torch.equal(actual, torch.where(info["attempted"][..., None], legacy, native))
            )
            for b in range(len(x)):
                for j in range(n // 2):
                    prefix = x[b, : 2 * j].numpy()
                    self.assertEqual(
                        tuple(info["first_pass"][b, j].tolist()), oracle.direct(prefix)
                    )
                    if info["attempted"][b, j]:
                        self.assertEqual(tuple(actual[b, j, :2].tolist()), oracle.select(prefix))
            mixed, carry, _, _ = prior_lookup.segment(x, [4, 12, 16, n], lookup)
            self.assertTrue(torch.equal(table, carry))
            self.assertTrue(torch.equal(actual, mixed))
            mutated = x.clone()
            mutated[:, 16:] = x[:, 2:3]
            alternate = prior_lookup.segment(mutated, [n], lookup)[0]
            self.assertTrue(torch.equal(actual[:, :9], alternate[:, :9]))

    def test_admission_and_cost(self):
        raw_widths, searches = [], []
        read = Pages.fetch
        search = torch.searchsorted

        def gather(obj, ids):
            raw_widths.append(ids.size(-1))
            return read(obj, ids)

        def find(events, keys):
            searches.append(keys.size(-1))
            return search(events, keys)

        x = examples()
        with (
            mock.patch.object(Pages, "fetch", gather),
            mock.patch.object(torch, "searchsorted", find),
        ):
            actual, _, _, (info,) = prior_lookup.segment(x, [20], lookup)
        self.assertEqual(raw_widths, [1, 46, 2, 16])
        self.assertEqual(searches, [160, 150, 160])
        self.assertEqual(info["first_pass"][:, 8].tolist(), [[4, 3], [2, 4], [2, 4], [2, 4]])
        self.assertEqual(actual[:, 8, :2].tolist(), [[1, 4], [2, 4], [2, 6], [2, 8]])
        self.assertEqual(info["attempted"][:, 8].tolist(), [False, True, True, True])
        self.assertEqual(info["failed"][:, 8].tolist(), [False, True, False, False])
        meter = info["lexical"]
        self.assertEqual(meter["posting_probes"], 40 * 62)
        self.assertEqual(meter["archive_gather_bytes"], 40 * 65 * 16 * 4)
        self.assertEqual(meter["ordered_segment_searches"], 40 * 47)
        self.assertEqual(meter["query_ordinal_gathers"], 40 * 23)
        self.assertEqual(meter["sorted_query_words"], 40 * 62)
        self.assertEqual(meter["writer_ordinal_gathers"], 4 * 20 * 31)
        self.assertEqual(meter["prior_probe_words"], 0)

        _, table, ids, splits = prior_lookup.segment(x, [12, 16], lookup)
        m = splits[-1]["lexical"]
        self.assertEqual(m["prior_probe_words"], 4 * 2 * 62)
        self.assertEqual(m["sorted_query_words"], 4 * 2 * 62)
        self.assertEqual(m["prior_posting_reads"], 4 * 2 * 62 + 2 * 4 * 4 * 31)
        before = table.clone()
        for _ in range(2):
            info = {}
            read_only, carry = lookup(None, torch.tensor([16]), 16, table, ids, 4, diagnostics=info)
            self.assertIs(carry, table)
            self.assertTrue(torch.equal(table, before))
            self.assertTrue(torch.equal(actual[:, 8], read_only[:, 0]))
            meter = info["lexical"]
            self.assertEqual(meter["prior_posting_reads"], 4 * 62)
            self.assertEqual(meter["archive_gather_bytes"], 4 * 65 * 16 * 4 * 2)
            for key in ("sorted_query_words", "ordered_segment_searches", "query_ordinal_gathers"):
                self.assertEqual(meter[key], 0)

    def test_training_branch_log(self):
        x = examples()
        info = {}
        native, direct, result = training.decide(x, torch.tensor([16]), info)
        self.assertEqual(direct[0, 0].tolist(), [4, 3])
        self.assertEqual(native[0, 0].tolist(), [1, 4])
        self.assertEqual(result[0, 0].tolist(), [1, 4])
        self.assertTrue(torch.equal(info["redirected"].flatten(), torch.tensor([0, 0, 1, 1])))
        rows = [
            dict(
                task="related",
                answers=[[256, 260]],
                annotations=[dict(answer=[256, 260], evidence=pages)],
            )
            for pages in ([16, 64], [32, 16], [32, 96], [32, 128])
        ]
        with mock.patch.multiple(prior_lookup.training.frozen, _LINKED=4, _QUERIES=1):
            measured = training.measure(rows, x.numpy().reshape(4, -1), size=2)
        counts = measured["all_queries"]["related"]
        self.assertEqual(counts["restored"], 1)
        self.assertEqual(counts["failed_changed"], 1)
        self.assertEqual(counts["redirected"], 2)
        self.assertEqual(counts["final_over_direct"], 3)
        self.assertEqual(counts["one_index_implied_hits"], 2)
        self.assertEqual(counts["restoration_gain"], 1)
        self.assertEqual(counts["failed_loss"], 1)
        self.assertEqual(counts["redirected_gain"], 2)
        lost = training._record("related", (4, 3), (1, 4), (4, 3), (1, 4), False, False)
        self.assertEqual(lost["restoration_loss"], 1)
        baseline = {
            scope: {t: dict(queries=4 if t == "related" else 0) for t in tasks}
            for scope, tasks in measured.items()
        }
        training.verify(measured, baseline)

    # Run identical boundary, frozen-reader and gradient checks on this policy.
    test_full_native_capacity = bind(
        prior_lookup.TestAdaptive.test_full_native_capacity_at_final_boundary, lookup=lookup
    )
    test_reader = torch.inference_mode()(
        bind(
            prior_tests.TestReader.test_common_prefix_and_frozen_weights.__wrapped__,
            reader=reader,
            text=text,
            first=prior_reader,
        )
    )
    test_activation_replay = bind(
        prior_tests.TestReader.test_checkpoint_replay_on_random_tiny_model, reader=reader
    )
