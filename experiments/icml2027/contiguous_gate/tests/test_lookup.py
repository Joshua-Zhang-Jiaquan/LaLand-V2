"""Unsealed synthetic prefixes only. Independent rank, history and reader checks."""

from unittest import TestCase, mock

import torch

from architecture import corruption, lexical
from architecture.archive import Pages
from contiguous_gate import reader
from contiguous_gate.lookup import cutoff, lookup
from cycle_four import model as standard


def _bucket(a, b):
    return (1 << 18) + (((a * 1000003) ^ (b * 104729)) % (1 << 18))


def _events(row):
    return set(row) | {_bucket(a, b) for a, b in zip(row, row[1:])}


def _rank(rows, start):
    """Build fresh chronological posting lists on just the requested prefix."""
    if len(rows) < 2:
        return [-1] * 62
    q = rows[-1]
    tails = {key: [] for key in _events(q)}
    for i in range(start, len(rows) - 1):
        for key in _events(rows[i]) & tails.keys():
            tails[key].append(i)
    unit = {v: 16 + i for i, v in enumerate(q)}
    pair = {p: 2 * (17 + i) for i, p in enumerate(zip(q, q[1:]))}
    scores = []
    for i in {v for hits in tails.values() for v in hits[-2:]}:
        r = rows[i]
        score = sum(unit.get(x, 0) for x in set(r))
        score += sum(pair.get(x, 0) for x in set(zip(r, r[1:])))
        if score:
            scores.append((score, i))
    order = [i for _, i in sorted(scores, reverse=True)]
    for i in range(len(rows) - 2, start - 1, -1):
        if len(order) >= 2:
            break
        if i not in order:
            order.append(i)
    return order + [-1] * (62 - len(order))


def reference(rows):
    """Suffix evidence must be on a remote member of the native first pair."""
    first = max(0, 16 * ((len(rows) * 16) // 256) - 240)
    native, local = _rank(rows, 0), _rank(rows, first)
    remote = [p for p in native[:2] if 0 <= p < first]
    hit = any(rows[p][j : j + 4] == rows[-1][-4:] for p in remote for j in range(12))
    redirect = bool(remote) and not hit
    return (local if redirect else native), native[:2], local[:2], hit, redirect


def route(x, pieces):
    """Simulate a batched training stream with arbitrary even page cuts."""
    ids = prior = None
    offset, result = 0, []
    for n in pieces:
        new = x[:, offset : offset + n]
        ids = Pages.append(ids, new)
        original = prior
        before = prior.clone() if prior is not None else None
        d = {}
        out, prior = lookup(
            new, offset + torch.arange(0, n, 2), offset, prior, ids, len(x), diagnostics=d
        )
        if before is not None:
            torch.testing.assert_close(before, original)
        result.append((out, d["native_pair"], d["local_pair"], d["remote_match"], d["redirected"]))
        offset += n
    assert offset == x.size(1)
    return tuple(torch.cat(t, 1) for t in zip(*result)), prior, ids


def prefill(x):
    """Independent native writer with no read calls."""
    ids = Pages((x,))
    _, prior = lexical.lookup(x, torch.arange(0, x.size(1), 2), 0, None, ids, len(x), skip=True)
    return prior, ids


def native_suffix(x, start):
    """Verify against an actual fresh native lookup with the remote prefix removed."""
    tail = x[:, start:]
    n = tail.size(1)
    prior, ids = prefill(tail)
    order, _ = lexical.lookup(None, torch.tensor([n]), n, prior, ids, len(x))
    return torch.where(order >= 0, order + start, order)


def unique(n=256):
    x = (50000 + torch.arange(n, dtype=torch.int32))[:, None].repeat(1, 16)
    x[-1] = torch.arange(200, 216)
    return x


class TestGate(TestCase):
    def check_read(self, pages):
        x = pages[None]
        n = len(pages)
        prior, ids = prefill(x)
        d = {}
        with mock.patch.object(Pages, "fetch", autospec=True, side_effect=Pages.fetch) as calls:
            out, same = lookup(None, torch.tensor([n]), n, prior, ids, 1, diagnostics=d)
        self.assertIs(same, prior)
        self.assertEqual([call.args[1].size(-1) for call in calls.call_args_list], [1, 62])
        self.assertEqual(d["lexical"]["posting_probes"], 62)
        self.assertEqual(d["lexical"]["gate_token_comparisons"], 96 if n >= 256 else 0)
        order, native, local, hit, redirect = reference(pages.tolist())
        self.assertEqual(out[0, 0].tolist(), order)
        self.assertEqual(d["native_pair"][0, 0].tolist(), native)
        self.assertEqual(d["local_pair"][0, 0].tolist(), local)
        self.assertEqual(d["remote_match"].item(), hit)
        self.assertEqual(d["redirected"].item(), redirect)
        begin = max(0, 16 * (n // 16) - 240) if redirect else 0
        self.assertTrue(torch.equal(out, native_suffix(x, begin)))
        return native, order[:2], hit

    def test_no_or_single_hit_and_fallback(self):
        x = unique()
        self.assertEqual(self.check_read(x), ([254, 253], [254, 253], False))
        x[15, :8] = x[-1, :8]
        self.assertEqual(self.check_read(x), ([15, 254], [254, 253], False))
        x[254, :3] = x[-1, 8:11]
        self.assertEqual(self.check_read(x), ([15, 254], [254, 253], False))
        x[16, :4] = x[-1, 8:12]
        self.assertEqual(self.check_read(x), ([15, 16], [16, 254], False))

    def test_tail_compaction(self):
        x = unique()
        x[7, :6] = x[-1, :6]
        for p, i in zip((18, 30, 42, 245, 246), range(6, 16, 2)):
            x[p, :2] = x[-1, i : i + 2]
        self.assertEqual(self.check_read(x), ([7, 246], [246, 245], False))
        self.assertEqual(reference(x.tolist())[0][:5], [246, 245, 42, 30, 18])

    def test_remote_offsets_and_pair_membership(self):
        for start in (0, 11, 12):
            x = unique()
            x[7, start : start + 4] = x[-1, -4:]
            x[9, :10] = x[-1, :10]
            expected = [9, 7] if start < 12 else [254, 253]
            self.assertEqual(self.check_read(x), ([9, 7], expected, start < 12))
        # A local match and a third-ranked remote match are both irrelevant.
        x = unique()
        x[15, :4] = x[-1, -4:]
        x[16, :12] = x[-1, 4:]
        x[7, :10] = x[-1, :10]
        self.assertEqual(self.check_read(x), ([16, 7], [16, 254], False))
        # When the first two are local, the original distant tail is preserved.
        x[29, :10] = x[-1, :10]
        self.assertEqual(self.check_read(x), ([16, 29], [16, 29], False))

    def test_collision_and_duplicate_local_tie(self):
        x = unique()
        x[-1, :2] = 0
        x[-1, -1] = (1 << 18) - 1
        x[3, :9] = x[-1, 2:11]
        conflict = [104729, 1000003 % (1 << 18)]
        self.assertEqual(_bucket(*conflict), _bucket(0, 0))
        x[7, :2] = torch.tensor(conflict)
        x[15, :2] = torch.tensor(conflict)
        x[16, ::2] = x[20, ::2] = 0
        self.assertEqual(self.check_read(x), ([3, 20], [20, 16], False))
        # Mix these same postings across the segment boundary.
        data = torch.cat((x, unique(2)))[None]
        terms, _, _ = route(data, [32, 222, 4])
        self.assertEqual(terms[0][0, -1].tolist(), reference(x.tolist())[0])

    def test_stream_replay_breakpoints_and_future(self):
        x = torch.randint(
            0, 600, (2, 286, 16), generator=torch.Generator().manual_seed(42), dtype=torch.int32
        )
        x[1] %= 7
        # The same physical page is distant at 4096 tokens and local at 4064.
        x[0] = unique(286)
        for p, start in [(253, 300), (255, 400), (269, 500), (271, 600)]:
            x[0, p] = torch.arange(start, start + 16)
            page = 15 if p < 269 else 16
            j = 8 if p % 4 == 3 else 0
            x[0, page, j : j + 8] = x[0, p, :8]
        before = x.clone()
        terms, table, _ = route(x, [286])
        self.assertEqual(terms[-1][0, [127, 128, 135, 136]].tolist(), [False, True, False, True])
        for batch, row in enumerate(x.tolist()):
            for i in range(0, len(row), 2):
                values = tuple(v[batch, i // 2].tolist() for v in terms)
                self.assertEqual(values, reference(row[:i]))
        split, carry, _ = route(x, [2, 220, 32, 2, 14, 16])
        torch.testing.assert_close(split, terms)
        self.assertTrue(torch.equal(table, carry))
        native, _ = prefill(x)
        self.assertTrue(torch.equal(native, table))
        changed = x.clone()
        changed[:, 256:] = changed[:, 255:256].clone()
        again, _, _ = route(changed, [286])
        torch.testing.assert_close(
            tuple(v[:, :129] for v in again), tuple(v[:, :129] for v in terms)
        )
        self.assertTrue(x.equal(before))

    def test_limits_validation_and_commit(self):
        self.assertEqual(
            cutoff(torch.tensor([0, 2, 254, 256, 270, 272, 32766])).tolist(),
            [0, 0, 0, 16, 16, 32, 32512],
        )
        d = {}
        out, state = lookup(None, torch.tensor([0]), 0, None, None, 1, diagnostics=d)
        self.assertTrue((out == -1).all())
        self.assertIsNone(state)
        self.assertEqual(d["lexical"]["gate_queries"], 0)
        x = unique()[None]
        ids, d = Pages((x,)), {}
        out, state = lookup(x, torch.arange(0, 256, 2), 0, None, ids, 1, skip=True, diagnostics=d)
        self.assertIsNone(out)
        self.assertTrue(torch.equal(state, prefill(x)[0]))
        self.assertEqual(d["lexical"]["gate_queries"], 0)
        for invalid in (254, 257, 258):
            with self.assertRaises(ValueError):
                lookup(None, torch.tensor([invalid]), 256, state, ids, 1)
        with self.assertRaises(ValueError):
            lookup(None, torch.tensor([32768]), 32768, state, ids, 1)
        with self.assertRaises(ValueError):
            lookup(x, torch.arange(0, 256, 2), 0, None, ids, 1, text_vocab=512)

    def test_last_aligned_query(self):
        # A compact construction of a valid prior at the maximum context.
        # All omitted pages have identical postings to the last three fillers.
        n, first = 32766, 32512
        x = torch.full((1, n, 16), 501, dtype=torch.int32)
        x[0, -1] = torch.arange(1, 17)
        x[0, first - 1, :8] = x[0, -1, :8]
        x[0, first, :3] = x[0, -1, 8:11]
        prior = torch.full((1, *lexical.INDEX_SHAPE), -1, dtype=torch.int32)
        for p in (first - 1, first, n - 4, n - 3, n - 2, n - 1):
            for code in _events(x[0, p].tolist()):
                prior[0, code, 1:] = prior[0, code, :2].clone()
                prior[0, code, 0] = p
        d = {}
        out, _ = lookup(None, torch.tensor([n]), n, prior, Pages((x,)), 1, diagnostics=d)
        self.assertEqual(d["native_pair"].tolist(), [[[first - 1, first]]])
        self.assertTrue(torch.equal(out, native_suffix(x, first)))
        self.assertEqual(out[0, 0, :2].tolist(), [first, n - 2])


def example():
    x = torch.full((1, 256, 16), 90, dtype=torch.long)
    x[0, -1] = torch.arange(1, 17)
    x[0, 15, :8] = x[0, -1, :8]
    return x.flatten(1)


class TestReader(TestCase):
    @torch.no_grad()
    def test_shared_weights_and_forced_control(self):
        x = example()
        for arm in standard.ARMS:
            torch.manual_seed(42)
            native = standard.make(arm, "tiny").eval()
            flags = [p.requires_grad for p in native.parameters()]
            variant = reader.view(native)
            self.assertEqual(flags, [p.requires_grad for p in native.parameters()])
            self.assertFalse(any(p.requires_grad for p in variant.parameters()))
            state = native.commit(x)
            other = variant.commit(x)
            self.assertTrue(torch.equal(state.index, other.index))
            self.assertTrue(torch.equal(state.full, other.full))
            y = torch.full((1, 1, 32), native.cfg.mask_id, dtype=torch.long)
            rot = native.rotation(y, x.size(1))

            def read(m, diag):
                return m.prepare(
                    y, rot, False, False, state, diagnostics=diag, seeds=42, read_only=True
                )

            diag = {}
            original = read(native, {})
            gated = read(variant, diag)
            self.assertEqual(original[2].tolist(), [[[15, 254]]])
            self.assertEqual(gated[2].tolist(), [[[254, 253]]])
            self.assertTrue(diag["redirected"].item())
            control = read(native, {"force": gated[2]})
            torch.testing.assert_close(gated[:3], control[:3], rtol=0, atol=0)

    def test_training_replay_on_redirect(self):
        x = torch.cat((example(), torch.arange(1, 33)[None]), 1)
        noise = corruption(x, torch.zeros_like(x), 42, decoder="ar")
        torch.manual_seed(42)
        m = reader.make("H2", "tiny")
        torch.manual_seed(42)
        original = standard.make("H2", "tiny")
        torch.testing.assert_close(m.state_dict(), original.state_dict())
        with self.assertRaises(ValueError):
            reader.view(original)

        def gradients(policy):
            m.zero_grad(set_to_none=True)
            loss = m(x, *noise, policy=policy, segment=4096)[0].sum() / x.numel()
            loss.backward()
            grad = [p.grad for p in m.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grad))
            return loss.detach(), grad

        # Compare the first read of a new segment to the interior of one
        # packed pass including the same future pages.
        torch.testing.assert_close(gradients(None), gradients((1, 1024, 0)), rtol=2e-4, atol=2e-6)
