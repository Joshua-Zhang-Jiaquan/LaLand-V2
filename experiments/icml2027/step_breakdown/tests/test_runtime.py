"""No model, scheduler or runtime libraries. Exercise lifetimes with fake clocks."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from types import FunctionType, SimpleNamespace as NS
from unittest import TestCase

from step_breakdown.runtime import _Marks, _observe, _timed, _tiny


class Event:
    def __init__(self, device, stream):
        self.device, self.stream, self.writes = device, stream, 0

    def record(self, stream):
        assert stream == self.stream
        self.device.now += 1
        self.writes += 1
        self.tick = self.device.now

    def elapsed_time(self, end):
        assert self.device.done, "read a timestamp before update synchronization"
        return float(end.tick - self.tick)


class Clock:
    index = 3
    now = 0
    current = "main"
    done = False

    def default_stream(self, device):
        return "main"

    def current_stream(self, device):
        return self.current

    def current_device(self):
        return self.index

    def Event(self, *, enable_timing):
        assert enable_timing
        return Event(self, self.current)


class Stop(Exception):
    pass


class Head:
    def loss(self, item):
        if isinstance(item, Stop):
            raise item
        return item


class Student:
    def __init__(self, device):
        self.copy_head, self.witness = Head(), Counter()
        tiny = device.type == "cpu"
        self._candidate = NS(device=device, segment=64 if tiny else 4096,
                             width=256 if tiny else 131072, arm="D2")
        self._in_row = False
        self._lease = None

    def prepare(self, x, rot, ck, labels, past):
        return x

    def denoise(self, x):
        return x


class Rows:
    def __init__(self, data):
        self.data = data

    @contextmanager
    def row(self, ddp, members):
        net = ddp.module
        net._in_row = True
        net._lease = NS(entered=False, forward_done=False, ce_backward=False,
                        counts=NS(forward=0, replay=0))
        try:
            yield
        finally:
            net._in_row = False
            net._lease = None


def exercise(net, n, linked, replay):
    lease = net._lease
    lease.entered = True
    lease.forward_done = lease.ce_backward = replay
    calls = n if linked or n == 4 else 512
    setattr(lease.counts, "replay" if replay else "forward", calls)
    net.witness["empty_replay" if replay else "empty"] += n - 1 if linked else 0
    if replay:
        net.witness["backward"] += 1 if linked else calls
    for i in (reversed(range(n)) if replay else range(n)):
        x = object()
        pages = net._candidate.segment * i // 16
        past = NS(keys=NS(size=lambda dim: pages)) if i else None
        assert net.prepare(x, None, False, True, past) is x
        assert net.denoise(x) is x
        if replay:
            sent = Stop()
            try:
                net.copy_head.loss(sent)
            except Stop as caught:
                assert sent is caught
            else:
                raise AssertionError("the replay stop was swallowed")
        else:
            assert net.copy_head.loss(x) is x


class Sections:
    def __init__(self, clock):
        self.clock = clock
        self.stream = "main"
        self.samples = [None] * 10

    def start(self, j):
        event = self.clock.Event(enable_timing=True)
        event.record(self.stream)
        self.samples[j] = (event, None)

    def finish(self):
        return [.01, .1, .2, .2] * 2 + [.1, .1]


def fake_update(clock, net):
    rows = _Rows(NS(rows=[dict(task="linked"), dict(task="plain")]))
    timer = Sections(clock)
    for k in range(2):
        with rows.row(NS(module=net), [k]):
            for replay in (False, True):
                timer.start(k * 4 + 2 + int(replay))
                exercise(net, 32, k == 0, replay)
    clock.done = True
    return train.gather((dict(rank=0, seconds=2.), 123, timer.finish()))


def fake_bind(fn, **replacements):
    return FunctionType(fn.__code__, {**fn.__globals__, **replacements})


class Runtime(TestCase):
    def test_event_lifetimes_private_gather_and_restoration(self):
        d, clock, records = NS(type="cuda", index=3), Clock(), []
        net = Student(d)
        marks = _Marks(d, clock)
        self.assertEqual(len(marks.events), 768)
        self.assertTrue(all(event.writes == 1 for event in marks.events))

        def peers(payload):
            group = []
            for rank in range(8):
                worker, elapsed, (sections, detail) = deepcopy(payload)
                worker["rank"] = rank
                for slot, row in enumerate(detail):
                    if rank:
                        row["linked"] = rank in ((0, 2), (4, 6))[slot]
                        row["ce"] = ([32, 32, 31, 31, 1] if row["linked"]
                                     else [512, 512, 0, 0, 512])
                group.append((worker, elapsed, (sections, detail)))
            return group

        base = NS(STEPS=[], Batch=None, Targets=None, consensus=None, gather=peers)
        engine = NS(_Rows=Rows, Sections=Sections, train=base, _update=fake_update)
        timed = _timed(engine, fake_bind, marks, 9, records)
        observed = timed(clock, net)
        self.assertIs(engine.train.gather, peers)
        self.assertEqual(len(records), 8)
        self.assertTrue(all(len(row[2]) == 10 for row in observed))
        self.assertEqual(records[0][0]["replay"][0], [31, .001, .002, .003, .004, .005, .006])
        self.assertEqual(records[0][1]["ce"], [512, 512, 0, 0, 512])
        self.assertTrue(all(event.writes == 2 for event in marks.events))
        self.assertNotIn("denoise", vars(net))
        self.assertNotIn("prepare", vars(net))
        self.assertNotIn("loss", vars(net.copy_head))
        self.assertIsNone(net._lease)
        with self.assertRaises(ValueError):
            marks.mark()

    def test_first_error_escapes_and_unbinds(self):
        device, clock = NS(type="cuda", index=3), Clock()
        net = Student(device)
        marks = _Marks(device, clock)
        with Rows(None).row(NS(module=net), [0]):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                with _observe(net, True, marks):
                    raise RuntimeError("interruption")
            self.assertNotIn("prepare", vars(net))
            self.assertNotIn("denoise", vars(net))
            self.assertNotIn("loss", vars(net.copy_head))
            net.copy_head.loss = lambda x: x
            with self.assertRaises(ValueError), _observe(net, True, marks):
                pass
            self.assertNotIn("prepare", vars(net))
            self.assertNotIn("denoise", vars(net))
        clock.current = "another"
        with self.assertRaises(ValueError):
            marks.mark()

    def test_mirror_uses_no_device(self):
        device = NS(type="cpu")
        net, marks, detail = Student(device), _Marks(device, None), []
        for k in range(2):
            with Rows(None).row(NS(module=net), [k]), _observe(net, k == 0, marks) as item:
                exercise(net, 4, k == 0, False)
                exercise(net, 4, k == 0, True)
            detail.append(item)
        self.assertEqual(marks.used, 96)
        relative = NS(samples=[(0, None)] * 10)
        for i, row in enumerate(detail):
            for j, name in enumerate(("forward", "replay")):
                relative.samples[i * 4 + 2 + j] = (row[name]._records[0][1], None)
        marks.finish(relative, detail)
        _tiny(9, 0, [.5] * 10, detail)
        with self.assertRaises(ValueError):
            _tiny(9, 1, [.5] * 10, detail)
