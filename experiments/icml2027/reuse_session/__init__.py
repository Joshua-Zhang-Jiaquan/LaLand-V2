"""Private per-machine reuse of the generated D2 teacher and decoder. No worker entry."""

from inspect import signature
from threading import get_ident
from types import SimpleNamespace

__all__ = ["Session"]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _same(actual, expected):
    _require(type(actual) is dict and actual == expected
             and all(type(x) is int for x in actual.values()), "wrong reuse work counts")


def _coverage(kind, enhanced, audit, completed, decoder, refreshed, captured, rows, audited):
    """Cross-check independent work counters for completed updates on one rank."""
    _require(kind in ("cuda", "cpu") and type(completed) is int and 0 <= completed <= 120
             and type(enhanced) is type(audit) is bool, "invalid reuse geometry")
    n = 2 * completed
    cuts = n * (32 if kind == "cuda" else 4)
    copies = n * (112 if kind == "cuda" else 16) if enhanced else 0
    _same(decoder, dict(rows=n, initial=cuts, reused=cuts, backward=cuts))
    _same(dict(rows=rows, audited=audited), dict(rows=n, audited=n if audit else 0))
    if enhanced:
        _same(refreshed, dict(rows=n, initial=cuts, backward=cuts, refreshes=copies))
    else:
        _require(refreshed is None, "reference decoder was replaced")
    replays = 0
    if enhanced and kind == "cuda":
        replays = cuts - n
        _same(captured, dict(rows=n, first=n, continuations=replays, replays=replays))
    else:
        _require(captured is None, "unexpected teacher replay")
    return dict(decoder, teacher_rows=rows, audited=audited, refreshes=copies,
                teacher_replays=replays)


def _decoder(net, enhanced):
    from confirmation_training.binding import bind
    from replay_row import Session as Replay

    if enhanced:
        from decoder_refresh import Engine

        class Refresh(Replay):
            __init__ = bind(Replay.__init__, Engine=Engine)

        session = Refresh(net)
    else:
        from decoder_replay import Engine

        session = Replay(net)
    _require(type(session.engine) is Engine, "unexpected decoder implementation")
    return session


def _compare(x, reference):
    import torch

    _require(x.shape == reference.shape and x.dtype == reference.dtype
             and x.device == reference.device and reference.is_contiguous()
             and not reference.requires_grad
             and x.untyped_storage().data_ptr() != reference.untyped_storage().data_ptr()
             and torch.equal(x.view(torch.uint8), reference.view(torch.uint8))
             and bool(torch.isfinite(x).all()), "different or invalid frozen teacher target")


def _identity(m):
    return (id(m.ddp), id(m.ddp.module), id(m.opt), id(m.teacher), m.teacher_pin,
            m.initial["count"])


class Session:
    """One candidate=True machine from build through its final local update."""

    def __init__(self, machine, enhanced: bool, audit: bool):
        from decoder_graph.check import rng
        from generated_device.build import Machine
        from teacher_cast import _witness

        _require(type(machine) is Machine and machine.candidate is True
                 and type(enhanced) is type(audit) is bool, "expected a generated D2 candidate")
        self._machine = machine
        self._identity = _identity(machine)
        self._offset = self._identity[-1]
        _require(type(self._offset) is int and self._offset in ((0, 1) if audit else (0,)),
                 "unexpected generated restore")
        self._enhanced, self._audit = enhanced, audit
        self._thread = get_ident()
        self._busy = self._closed = False
        self._rows = self._audited = self._completed = 0
        self._encoder = self._decoder = None
        net = machine.ddp.module
        self._device = net._candidate.device
        group = machine.ddp.process_group
        self._rank, self._world = group.rank(), group.size()
        _require(0 <= self._rank < self._world and (
            (self._device.type == "cpu" and self._world == 2)
            or (self._device.type == "cuda" and self._world == 8 and self._device.index == self._rank)
        ), "expected two CPU ranks or eight H100 ranks")
        self._frozen = _witness(machine.teacher, self._device)
        self._rng = rng(self._device)
        try:
            self._decoder = _decoder(net, enhanced)
            if enhanced and self._device.type == "cuda":
                from teacher_replay import Session as Encoder

                self._encoder = Encoder(machine.teacher, capture=True)
            self.check(0)
        except BaseException:
            self.close()
            raise

    def check(self, completed):
        """Require complete cumulative local coverage since this build, including after restore."""
        import torch
        from decoder_graph.check import rng
        from teacher_cast import _witness

        _require(not self._closed and not self._busy and self._thread == get_ident()
                 and type(completed) is int and completed == self._completed,
                 "inactive session or incorrect local update count")
        m, replay = self._machine, self._decoder
        _require(m.candidate is True and _identity(m) == self._identity
                 and m.ddp.process_group.rank() == self._rank
                 and m.ddp.process_group.size() == self._world
                 and not replay.open and not replay.failed and replay.net is m.ddp.module
                 and replay.net._lease is None and not replay.net._in_row
                 and _witness(m.teacher, self._device) == self._frozen,
                 "changed machine or unfinished decoder")
        _require(all(torch.equal(x, y) for x, y in zip(self._rng, rng(self._device), strict=True)),
                 "generated update changed RNG")
        return _coverage(
            self._device.type, self._enhanced, self._audit, completed, replay.counts(),
            replay.engine.counts() if self._enhanced else None,
            self._encoder.counts() if self._encoder is not None else None, self._rows, self._audited,
        )

    def _targets(self, cfg, teacher, root):
        """Preserve the generated target constructor and its label policy."""
        import torch
        from generated_step.rows import FIRST, SEED, Generated
        from training.targets import Targets

        machine = self._machine
        _require(self._busy and root is None and machine.teacher is teacher
                 and cfg is machine.ddp.module.cfg and cfg.supervision == "none",
                 "unexpected teacher or labels")
        native = Targets(cfg, teacher, None)
        _require(native.labels is False, "labels forbidden")
        reference = Targets(cfg, teacher, None) if self._audit else None
        start = self._rows
        _require(start == 2 * self._completed
                 and (self._encoder is not None) == (self._enhanced and self._device.type == "cuda"),
                 "out-of-order extraction or missing teacher replay")

        def extract(bundle, indices, rows, seeds):
            slot = self._rows - start
            index = self._rank + slot * self._world
            step = FIRST + self._offset + self._completed
            x = rows[0]
            _require(self._busy and self._thread == get_ident() and slot in (0, 1)
                     and start == 2 * self._completed
                     and type(bundle) is Generated and bundle.tiny is (self._device.type == "cpu")
                     and bundle.step == step and indices == [index]
                     and seeds == [SEED + 64 * step + index]
                     and x.shape == (1, bundle.width) and x.device == self._device
                     and x.dtype == torch.long and x.is_contiguous(), "unexpected generated row")
            version = x._version
            if self._encoder is None:
                opts = native(bundle, indices, rows, seeds)
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    opts = dict(seeds=seeds, teacher=self._encoder(teacher, x))
            target = opts["teacher"]
            _require(opts.keys() == {"seeds", "teacher"} and opts["seeds"] is seeds
                     and target.shape == (*x.shape, teacher.cfg.d_model) and target.device == x.device
                     and target.dtype == (torch.bfloat16 if x.is_cuda else torch.float32)
                     and target.is_contiguous() and not target.requires_grad and not target.is_inference(),
                     "unexpected generated target")
            if reference is not None:
                oracle = reference(bundle, indices, rows, seeds)
                _require(oracle.keys() == opts.keys() and oracle["seeds"] is seeds,
                         "changed teacher options")
                _compare(target, oracle["teacher"])
                self._audited += 1
            _require(x._version == version, "input changed during teacher extraction")
            self._rows += 1
            return opts

        extract.labels = native.labels
        return extract

    def _call(self, fn, machine, args, kwargs):
        from confirmation_training.binding import bind
        from generated_step.rows import FIRST, LAST
        from training import train
        from training.targets import Targets

        if self._audit:
            from generated_device.trajectory import _update
        else:
            from sustained_step.engine import _update

        _require(fn is _update and fn.__globals__["train"] is train and train.Targets is Targets,
                 "unexpected update function or target source")
        call = signature(fn).bind(machine, *args, **kwargs).arguments
        number = self._completed + self._offset
        key, wanted = ("step", FIRST + number) if self._audit else ("count", 1 + number)
        _require(call["device"] == self._device and type(call[key]) is int and call[key] == wanted
                 and number < (2 if self._audit else LAST - FIRST + 1), "wrong device or update")
        private = SimpleNamespace(Batch=train.Batch, STEPS=train.STEPS, gather=train.gather,
                                  consensus=train.consensus, Targets=self._targets)
        run = bind(fn, train=private)
        with self._decoder.active():
            return run(machine, *args, **kwargs)

    def update(self, fn, machine, *args, **kwargs):
        """Run an original synthetic update, preserving its result and memory-failure protocol."""
        _require(not self._closed and not self._busy and self._thread == get_ident(),
                 "closed or concurrent reuse session")
        try:
            _require(machine is self._machine, "different machine")
            self.check(self._completed)
            self._busy = True
            try:
                result = self._call(fn, machine, args, kwargs)
            finally:
                self._busy = False
            if self._audit and result[0] is None:
                self.close()  # The upstream caller emits the memory failure and stops.
            else:
                self._completed += 1
                self.check(self._completed)
            return result
        except BaseException:
            self.close()
            raise

    def close(self):
        """Close once after success or failure, including before discarding a restored machine."""
        if self._closed:
            return
        _require(not self._busy and self._thread == get_ident(), "session still active")
        self._closed = True
        try:
            if self._encoder is not None:
                self._encoder.close()
        finally:
            self._encoder = self._decoder = self._machine = self._rng = None
