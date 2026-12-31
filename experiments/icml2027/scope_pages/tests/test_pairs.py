"""Generated CPU reruns with independently cropped lexical state."""

from unittest import TestCase
from unittest.mock import patch

import torch

from architecture import archive, lexical
from cycle_four import model
from scope_pages import pairs, from_diagnostics


def ranked(pages, offset):
    """Rebuild the actual prefix index in chunks, then score one segment or read-only query."""
    ids = prior = None
    b, n, _ = pages.shape
    for i in range(0, offset, 256):
        piece = pages[:, i : min(i + 256, offset)]
        ids = archive.Pages.append(ids, piece)
        pos = torch.arange(i, i + piece.size(1), 2)
        _, prior = lexical.lookup(piece, pos, i, prior, ids, b, skip=True)
    block = pages[:, offset:] if n > offset else None
    if block is not None:
        ids = archive.Pages.append(ids, block)
    pos = torch.arange(offset, max(n, offset + 2), 2)
    return lexical.lookup(block, pos, offset, prior, ids, b)[0]


def cropped(pages, offset, start):
    local = ranked(pages[:, start:], offset - start)[..., :2]
    return torch.where(local < 0, -1, local + start)


def generated(n, seed, high=64):
    return torch.randint(
        high, (1, n, 16), generator=torch.Generator().manual_seed(seed), dtype=torch.int32
    )


class Scopes(TestCase):
    def check_crop(self, pages, offset, start):
        scores = ranked(pages, offset)
        pos = offset + torch.arange(0, 2 * scores.size(1), 2)
        original = scores.clone()
        full, recent = pairs(scores, pos, start=start)
        self.assertTrue(torch.equal(full, original[..., :2]))
        self.assertTrue(torch.equal(recent, cropped(pages, offset, start)))
        self.assertTrue(torch.equal(scores, original))
        return full, recent

    def test_empty_and_short_history(self):
        for offset in (0, 2, 4, 8):
            for start in range(0, offset + 1, 2):
                for n in (offset, offset + 8):
                    self.check_crop(generated(n, 108), offset, start)

    def test_repeats_ties_collisions_and_fallback(self):
        # Page 11 supplies the query. The latest eligible page is 10.
        for hits, expected, local in [
            ((), [10, 9], [10, 9]),
            ((4,), [4, 10], [10, 9]),
            ((4, 5), [5, 4], [10, 9]),
            ((2, 4, 8), [8, 4], [8, 10]),
            ((10,), [10, 9], [10, 9]),
            ((5, 7, 10), [10, 7], [10, 7]),
        ]:
            pages = torch.arange(14 * 16, dtype=torch.int32).reshape(1, 14, 16) + 1000
            pages[0, 11, 0] = 1
            for page in hits:
                pages[0, page] = 1
            full, recent = self.check_crop(pages, 12, 6)
            self.assertEqual(full[0, 0].tolist(), expected)
            self.assertEqual(recent[0, 0].tolist(), local)
        pages = torch.arange(14 * 16, dtype=torch.int32).reshape(1, 14, 16) + 1000
        pages[0, 11, :2] = torch.tensor([1, 386])
        pages[0, 8, :2] = torch.tensor([2, 271])
        hashes = lexical._buckets(pages)
        self.assertEqual(hashes[0, 11, 16].item(), hashes[0, 8, 16].item())
        full, recent = self.check_crop(pages, 12, 6)
        self.assertEqual(full.tolist(), [[[10, 9]]])
        self.assertTrue(torch.equal(full, recent))

    def test_shortlist_can_lose_both_hits(self):
        pages = torch.arange(24 * 16, dtype=torch.int32).reshape(1, 24, 16) + 2000
        pages[0, 21] = torch.arange(1, 17)
        pages[0, :16, 0] = torch.arange(9, 17).repeat_interleave(2)
        pages[0, 16:18, 0] = torch.tensor([1, 2])
        full, recent = self.check_crop(pages, 22, 16)
        self.assertEqual(full.tolist(), [[[15, 14]]])
        self.assertEqual(recent.tolist(), [[[17, 16]]])
        shortlist = ranked(pages, 22)[..., :16]
        self.assertTrue(((shortlist >= 0) & (shortlist < 16)).all())
        with self.assertRaises(ValueError):
            pairs(shortlist, torch.tensor([22]), start=16)

    def test_generated_cuts(self):
        # 3,888 queries from constant IDs through a large vocabulary.
        for seed in range(12):
            pages = generated(64, 456 + seed, (1, 2, 7, 31, 119, 248070)[seed % 6])
            for offset in (8, 30, 48):
                scores = ranked(pages, offset)
                for start in range(0, offset + 1, 4):
                    full, recent = pairs(scores, torch.arange(offset, 64, 2), start=start)
                    self.assertTrue(torch.equal(full, scores[..., :2]))
                    self.assertTrue(torch.equal(recent, cropped(pages, offset, start)))

    def test_future_mutation(self):
        pages = torch.cat([generated(48, 19), generated(48, 73, 248070)])
        original = self.check_crop(pages, 32, 16)
        for i in range(8):
            changed = pages.clone()
            changed[:, 32 + 2 * i :] = generated(16 - 2 * i, 101 + i)
            trial = self.check_crop(changed, 32, 16)
            for old, new in zip(original, trial, strict=True):
                self.assertTrue(torch.equal(old[:, : i + 1], new[:, : i + 1]))

    def test_131072_generated_id_index_only(self):
        pages = generated(8192, 22, 248070)
        pages[0, 8175] = pages[0, 102]
        pages[0, 8175, :4] = pages[0, 4096, :4]
        full, recent = self.check_crop(pages, 8176, 4096)
        self.assertEqual(full.shape, (1, 8, 2))
        self.assertEqual(full[0, 0, 0].item(), 102)
        self.assertEqual(recent[0, 0, 0].item(), 4096)

    @torch.inference_mode()
    def test_model_prepare_and_bad_inputs(self):
        pages = generated(32, 11)
        net = model.make("F2", "tiny").eval()
        x, y = pages.reshape(1, 16, 32).long().chunk(2, dim=1)
        a = net.prepare(x, net.rotation(x, 0), training_labels=False, commit_only=True)
        d = {}
        _, _, selected, _, _ = net.prepare(
            y, net.rotation(y, 256), training_labels=False, past=a, diagnostics=d
        )
        with (
            patch.object(archive.Pages, "fetch", side_effect=AssertionError("second gather")),
            patch.object(lexical, "lookup", side_effect=AssertionError("second lookup")),
            patch.object(lexical, "_rerank", side_effect=AssertionError("second rerank")),
        ):
            full, recent = from_diagnostics(d, offset=16, start=8)
        self.assertTrue(torch.equal(full, selected))
        self.assertTrue(torch.equal(recent, cropped(pages, 16, 8)))
        for offset, start in ((16, True), (16, 7), (18, 8), (16, 18), (15, 8)):
            with self.assertRaises(ValueError):
                from_diagnostics(d, offset=offset, start=start)
        for change in (dict(force=full), dict(selected=full.flip(-1)), dict(no_sparse=True)):
            with self.assertRaises(ValueError):
                from_diagnostics(dict(d, **change), offset=16, start=8)
        bad = d["candidates"].clone()
        bad[0, 0, 0] = 15
        with self.assertRaises(ValueError):
            pairs(bad, torch.arange(16, 32, 2), start=8)
