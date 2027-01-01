"""Generated one-thread CPU checks of native training, replay, and failure cleanup."""

from contextlib import contextmanager
from unittest import TestCase

import torch

from architecture import archive, lexical, network
from confirmation_training.binding import bind
from cycle_three import model as aligned
from route_replay.plan import shortlists
import state_device
from state_joint import audit
from state_loop import model
from state_route import row_scope
from state_route.plan import Cache, _pack
from stream_cast.replay import exact

CPU = torch.device("cpu")


def request(arm="D2", width=288):
    return state_device.Candidate(arm=arm, size="tiny", width=width, device=CPU, mode="cpu_mirror")


class Meter(audit.CounterMode):
    """Count the native event sort independently of the shortlist cache counters."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.sorts = dict(forward=0, backward=0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.sort.default:
            x = args[0]
            if x.dtype == torch.long and x.shape in (
                (1, 2 * lexical.EVENTS),
                (1, 4 * lexical.EVENTS),
            ):
                self.sorts[self.phase] += 1
        return super().__torch_dispatch__(func, types, args, kwargs)


def treatment(req, seen):
    pending = []

    def inputs(*args):
        result = req.inputs(*args)
        pending.append(result[0][0])
        return result

    @contextmanager
    def scope(net):
        (source,) = pending
        pending.clear()
        with state_device.row_scope(net) as head, row_scope(net, source) as routes:
            yield head
        seen.append(routes)

    return bind(audit._step, _row=bind(audit._row, inputs=inputs, row_scope=scope))


class Trajectory(TestCase):
    def test_all_students(self):
        self.assertEqual(torch.get_num_threads(), 1)
        samples = [audit.fixture(i) for i in (1, 2)]
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                cfg = audit.settings(arm)
                for step, sample in enumerate(samples, 1):
                    width = sample[1].size(1)
                    req = request(arm, width)
                    factory = bind(audit.machine, make=lambda _: req.make())
                    if step == 1:
                        pairs = [factory(arm, True) for _ in range(2)]
                    else:
                        restore = bind(audit.reference.restore, machine=factory)
                        pairs = [restore(*pair, arm, True) for pair in pairs]
                    exact(*map(audit._registration, pairs), "registration")
                    exact(*(dict(net.named_buffers()) for net, _ in pairs), "teacher basis")
                    seen = []
                    baseline = bind(
                        audit._step,
                        _row=bind(audit._row, inputs=req.inputs, row_scope=state_device.row_scope),
                    )
                    meters = [Meter(net.cfg) for net, _ in pairs]
                    before = sample[1].clone()
                    left, right = [
                        run(pair, True, meter, cfg, sample, step)
                        for pair, meter, run in zip(
                            pairs, meters, (baseline, treatment(req, seen)), strict=True
                        )
                    ]
                    exact(
                        left, right, "outputs, replay, losses, gradients, clip, AdamW and weights"
                    )
                    exact(before, sample[1], "teacher")
                    self.assertEqual(meters[0].calls, meters[1].calls)
                    segments = len(range(0, width, req.segment))
                    self.assertEqual(len(seen), 4)
                    for counts in seen:
                        self.assertEqual((counts.forward, counts.replay), (segments, segments))
                        self.assertEqual(counts.bytes, width)
                        self.assertEqual(counts.posting_refs_bytes, segments * 6 * 2**20)
                    self.assertEqual(
                        meters[0].sorts, dict(forward=segments * 4, backward=segments * 4)
                    )
                    self.assertEqual(meters[1].sorts, dict(forward=segments * 4, backward=0))
                    self.assertNotIn("prepare", vars(pairs[1][0]))


def segments(source, segment):
    past = None
    for start in range(0, source.size(1), segment):
        new = source[:, start : start + segment].int().reshape(1, -1, 16)
        past = archive.Pages.append(past, new)
        offset = start // 16
        pos = torch.arange(offset, offset + new.size(1), 2)
        yield new, pos, offset, past


def visit(cache, replay, part, prior):
    new, pos, offset, ids = part
    return cache.lookup(
        replay, new, pos, offset, prior, ids, 1, skip=False, diagnostics=None, text_vocab=96
    )


class Plans(TestCase):
    def sweep(self, source):
        cache = Cache(source, 96, 4096)
        prior = None
        cases = []
        for part in segments(source, 4096):
            ranks, posting = visit(cache, False, part, prior)
            cases.append((part, prior, ranks, posting))
            prior = posting
        result = torch.cat([item[2][..., :16] for item in cases], dim=1)
        exact(result, shortlists(source, text_vocab=96).long(), "all sixteen lexical choices")
        for part, prior, ranks, posting in reversed(cases):
            replay, actual = visit(cache, True, part, prior)
            exact(replay, ranks[..., :16], "full 4K plan on replay")
            self.assertIs(actual, posting)
        cache.finish()
        self.assertEqual(cache.counts.bytes, source.numel())
        cache.close()
        self.assertIsNone(cache.source)
        self.assertFalse(cache.saved or cache.prior)
        return result

    def test_two_original_4k_cuts_and_future_invariance(self):
        self.assertEqual(torch.get_num_threads(), 1)
        original = torch.randint(96, (1, 8192), generator=torch.Generator().manual_seed(31))
        original[:, :4096:8] = 7
        first = self.sweep(original)
        changed = original.clone()
        start = 4096 + 32
        changed[:, start:] = (changed[:, start:] + 7) % 96
        second = self.sweep(changed)
        prefix = start // 32 + 1  # including the block whose clean IDs changed
        exact(first[:, :prefix], second[:, :prefix], "prefix causality")
        self.assertFalse(torch.equal(first[:, prefix:], second[:, prefix:]))

    def test_overflow_or_future(self):
        for bad in (-1, 96, 2**32 + 1):
            ids = torch.zeros((1, 64), dtype=torch.long)
            ids[0, 0] = bad
            with self.assertRaisesRegex(ValueError, "out-of-range"):
                Cache(ids, 96, 64)
        ranks = torch.full((1, 1, lexical.CANDIDATES), -1, dtype=torch.long)
        pos = torch.tensor([32766])
        ranks[..., 0] = 32764
        self.assertEqual(_pack(ranks, pos)[0, 0, 0].item(), 32764)
        for bad in (32765, 32768, -2):
            ranks[..., 0] = bad
            with self.assertRaisesRegex(ValueError, "predecessor"):
                _pack(ranks, pos)

    def test_replay_identity_and_versions(self):
        ids = torch.zeros((1, 128), dtype=torch.long)
        a, b = segments(ids, 64)
        for slot in (0, 2):
            cache = Cache(ids, 96, 64)
            _, prior = visit(cache, False, a, None)
            with self.assertRaisesRegex(ValueError, "prefix"):
                visit(cache, False, b, prior.clone())
            visit(cache, False, b, prior)
            cache.saved[4][slot].add_(0)
            with self.assertRaisesRegex(ValueError, "changed shortlist"):
                visit(cache, True, b, prior)
            cache.close()
        cache = Cache(ids, 96, 64)
        visit(cache, False, a, None)
        with self.assertRaisesRegex(ValueError, "changed segment"):
            visit(cache, True, (a[0] + 1, *a[1:]), None)
        visit(cache, True, a, None)
        with self.assertRaisesRegex(ValueError, "repeated"):
            visit(cache, True, a, None)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            cache.finish()
        cache.close()


class Guards(TestCase):
    def setUp(self):
        req = request()
        self.net = req.make()
        data, target = audit.fixture(2)
        self.rows, _, seeds = req.inputs(data, 0, [0], 2, CPU, audit.settings(req.arm))
        self.ids = self.rows[0]
        self.kwargs = dict(teacher=target[:1], seeds=seeds, segment=64, group=2)

    def tearDown(self):
        self.assertFalse(self.net._in_row or self.net._forward_pre_hooks)
        self.assertIsNone(self.net._lease)
        self.assertNotIn("prepare", vars(self.net))
        self.assertIs(self.net.prepare.__func__, aligned.Model.prepare)
        self.assertIs(network.Model.prepare.__globals__["lexical"], lexical)

    def test_wrong_source_or_lease(self):
        with self.assertRaises(ValueError), row_scope(self.net, self.ids):
            pass
        for other in (self.ids.view_as(self.ids), self.ids[:, :-1], self.ids.int()):
            with (
                self.assertRaises(ValueError),
                state_device.row_scope(self.net),
                row_scope(self.net, other),
            ):
                pass
        for other in (self.ids.clone(), self.ids.detach()):
            with (
                self.assertRaisesRegex(ValueError, "scoped input"),
                state_device.row_scope(self.net),
                row_scope(self.net, self.ids),
            ):
                self.net(other, *self.rows[1:], **self.kwargs)
        with (
            self.assertRaisesRegex(ValueError, "nested"),
            state_device.row_scope(self.net),
            row_scope(self.net, self.ids),
            row_scope(self.net, self.ids),
        ):
            pass

    def test_stale_master_or_row(self):
        for field in ("parameter", "buffer", "source"):
            expect = "changed lexical source" if field == "source" else "changed parameters"
            with (
                self.assertRaisesRegex(ValueError, expect),
                state_device.row_scope(self.net),
                row_scope(self.net, self.ids),
            ):
                with torch.no_grad():
                    if field == "parameter":
                        self.net.bos.add_(0)
                    elif field == "buffer":
                        self.net.refiner.target_basis.add_(0)
                    else:
                        self.ids.add_(0)
                self.net(*self.rows, **self.kwargs)

    def test_missing_backward(self):
        with (
            self.assertRaisesRegex(ValueError, "complete forward"),
            state_device.row_scope(self.net),
            row_scope(self.net, self.ids),
        ):
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                self.net(*self.rows, **self.kwargs)
