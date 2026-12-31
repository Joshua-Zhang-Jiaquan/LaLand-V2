from unittest import TestCase

import numpy as np
import torch

from architecture import lexical
from architecture.archive import Pages
from one_index.lookup import lookup
from one_index import oracle


def route(x, pieces, fn=lookup):
    ids = None
    prior = None
    offset = 0
    parts = []
    first = []
    for n in pieces:
        new = x[:, offset : offset + n]
        ids = Pages.append(ids, new)
        pos = offset + torch.arange(0, n, 2)
        before = prior.clone() if prior is not None else None
        diagnostics = {}
        b = len(x)
        out, carry = fn(new, pos, offset, prior, ids, b, diagnostics=diagnostics)
        if prior is not None:
            torch.testing.assert_close(prior, before)
        prior = carry
        offset += n
        if fn is lookup:
            first.append(diagnostics["first_pass"])
        parts.append(out)
    assert offset == x.size(1)
    return torch.cat(parts, 1), prior, ids, (torch.cat(first, 1) if first else None)


def fixture(width=80):
    g = torch.Generator().manual_seed(4285)
    x = torch.randint(248000, (3, width, 16), dtype=torch.int32, generator=g)
    x[0] %= 5
    x[1] %= 16
    x[2, :4] = 0
    x[2, 5::9, 1:] = x[2, 5::9, :1].clone()
    # A is the primary and C shares a different part of it.
    x[2, 10] = torch.arange(101, 117)
    x[2, 20, :8] = x[2, 10, 8:]
    x[2, 29, -8:] = x[2, 10, :8]
    return x


class TestHistory(TestCase):
    def test_batched_and_chunked(self):
        x = fixture()
        (data, table, ids, first) = route(x, [80])
        self.assertEqual(data.shape, (3, 40, 62))
        self.assertEqual(data[2, 15, :2].tolist(), [10, 20])
        self.assertNotEqual(first[2, 15, 1].item(), 20)
        for b in range(len(x)):
            for i in range(40):
                p = x[b, : 2 * i].numpy()
                self.assertEqual(oracle.select(p), tuple(data[b, i, :2].tolist()))
                self.assertEqual(oracle.direct(p), tuple(first[b, i].tolist()))
                valid = data[b, i][data[b, i] >= 0]
                self.assertTrue(bool((valid < 2 * i - 1).all()))
                self.assertEqual(len(valid.unique()), len(valid))
        for pieces in ([4, 26, 2, 48], [2, 14, 16, 32, 10, 6]):
            mixed, carry, _, proposals = route(x, pieces)
            self.assertTrue(torch.equal(mixed, data))
            self.assertTrue(torch.equal(proposals, first))
            self.assertTrue(torch.equal(carry, table))
        self.assertTrue(torch.equal(route(x, [80], fn=lexical.lookup)[1], table))

    def test_read_only(self):
        x = fixture()
        # Include a true query and a residual bigram hash collision in the newest
        # visible page. A clashing bucket must skip rank zero independently.
        x[2, 29, 0:2] = torch.tensor([0, 0])
        x[2, 10, 14:16] = torch.tensor([104729, 1000003 % (1 << 18)])
        for n in [2, 12, 30, 48]:
            before = x[:, :n].clone()
            _, table, ids, _ = route(x[:, :n], [n])
            meter = {}
            out, next_table = lookup(
                None, torch.tensor([n]), n, table, ids, len(x), diagnostics=meter
            )
            self.assertIs(next_table, table)
            self.assertEqual(meter["lexical"]["posting_probes"], 62 * len(x))
            self.assertEqual(meter["lexical"]["prior_probe_words"], 62 * len(x))
            self.assertEqual(meter["lexical"]["index_snapshot_bytes"], 0)
            native = route(x[:, : n + 2], [n + 2])[0][:, -1]
            self.assertTrue(torch.equal(out[:, 0], native))
            self.assertTrue(torch.equal(x[:, :n], before))
            for i, p in enumerate(before):
                self.assertEqual(
                    oracle.select(p.numpy()), tuple(out[i, 0, :2].tolist())
                )

    def test_future_mutation(self):
        x = fixture()
        changed = x.clone()
        changed[:, 30:] = x[:, 10:11].expand(-1, 50, -1)
        a = route(x, [80])[0]
        b = route(changed, [80])[0]
        self.assertTrue(torch.equal(a[:, :16], b[:, :16]))

    def test_skip(self):
        x = fixture()
        ids = Pages((x,))
        p, c = lookup(x, torch.arange(0, 80, 2), 0, None, ids, len(x), skip=True)
        self.assertIsNone(p)
        self.assertTrue(torch.equal(route(x, [80])[1], c))
        out, index = lookup(None, torch.tensor([0]), 0, None, None, 1)
        self.assertTrue((out == -1).all())
        self.assertIsNone(index)

    def test_reject(self):
        x = fixture()
        for pos, new in (
            (torch.tensor([2]), x[:, :2]),
            (torch.tensor([0]), x[:, :2].long()),
            (torch.tensor([0]), x[:, :2] - 248001),
        ):
            with self.assertRaises(ValueError):
                lookup(new, pos, 0, None, Pages((new,)), len(new))

    def test_only_verified_ids_reach_the_shortlist(self):
        from one_index.lookup import _finish

        direct = torch.arange(46)[None, None]
        # The first two verified pages are followed by exact lexical matches.
        for candidate, change in ((80, False), (80, True), (8, True)):
            result = _finish(
                direct, torch.tensor([[candidate]]), torch.tensor([[change]])
            )
            ids = result[result >= 0].tolist()
            expected = list(range(46))
            if change:
                if candidate in expected:
                    expected.remove(candidate)
                expected.insert(1, candidate)
            self.assertEqual(ids, expected)
            self.assertEqual(result.shape, (1, 1, 62))
