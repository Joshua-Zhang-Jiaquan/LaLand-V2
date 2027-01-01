"""A fresh D2 student's segmented decoder. The caller owns the update and DDP."""

from contextlib import contextmanager
from threading import get_ident

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from cycle_three.model import Address
from decoder_layout import model as shared
from decoder_replay import Engine
from state_device import _student
from stream_cast.candidate import require


def _bank(state, keys, values, ratio, present, blocked):
    return state, keys, values, shared.Layout(ratio, present, blocked)


class _Decode(torch.autograd.Function):
    """Expose each original parameter to DDP, and save only checkpoint inputs."""

    @staticmethod
    def forward(ctx, row, index, x, state, keys, values, cos, sin, ratio, present, blocked, *params):
        ctx.set_materialize_grads(False)
        ctx.row, ctx.index = row, index
        cut = (x, state, keys, values, cos, sin, ratio, present, blocked)
        ctx.save_for_backward(*cut)
        hidden, mass = row.visit(index, cut)
        ctx.mark_non_differentiable(mass)
        return hidden, mass

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dm):
        require(dy is not None and dm is None and not torch.is_grad_enabled(), "first derivatives only")
        # Unpacking can replay the containing segment. It must consume the
        # detached result from this very same row before the derivative runs.
        x, state, keys, values, cos, sin, ratio, present, blocked = (
            t.detach() for t in ctx.saved_tensors
        )
        row = ctx.row
        row.derivative(ctx.index)
        gradients = row.engine.backward(
            x, (cos, sin), _bank(state, keys, values, ratio, present, blocked), dy.detach()
        )
        require(len(gradients) == 4 + len(row.engine.parameters), "wrong VJP arity")
        # Row and index, four active inputs, rotation, layout, parameters.
        return (None, None, *gradients[:4], None, None, None, None, None, *gradients[4:])


class _Row:
    def __init__(self, session):
        self.session = session
        self.net = session.net
        self.lease = self.net._lease
        self.engine = session.engine
        self.original = self.net.prepare
        self.pending = None
        self.cache = {}
        self.initial, self.reused, self.backward = set(), set(), set()
        self.versions = tuple(t._version for t in self.engine.parameters)

    def _live(self):
        m = self.net
        require(
            self.session.open and self.lease is not None and m._lease is self.lease
            and m._in_row and self.lease.entered and m.training
            # During CUDA backward PyTorch can replay a checkpoint on an
            # autograd thread. The row lease and default stream own the cut.
            and (self.lease.forward_done or self.session.thread == get_ident()),
            "inactive, concurrent or expired decoder row",
        )

    def _unchanged(self):
        require(self.versions == tuple(t._version for t in self.engine.parameters),
                "decoder parameters changed within a row")

    def prepare(self, *args, **kwargs):
        self._live()
        require(len(args) == 5 and self.pending is None, "changed segment preparation")
        blocks, rot, _, _, past = args
        c = self.net.cfg
        index, rem = divmod(0 if past is None else past.keys.size(1) * c.page_size,
                            self.session.segment)
        require(rem == 0 and 0 <= index < self.session.n, "unaligned segment prefix")
        out = self.original(*args, **kwargs)
        self.pending = index, blocks, rot, out[0], out[1]
        return out

    def denoise(self, noisy, t, rot, plan, bank, ck=False, keep_body=0, streamed=False):
        self._live()
        m = self.net
        req = m._candidate
        require(
            self.pending is not None and shared._active.get() is m
            and not ck and keep_body == 0 and not streamed
            and torch.is_grad_enabled() and torch.is_autocast_enabled(req.device.type)
            and torch.get_autocast_dtype(req.device.type) == torch.bfloat16
            and not torch.is_autocast_cache_enabled()
            and len(bank) == 6 and type(bank[-1]) is Address
            and noisy.shape == (1, self.session.segment // 32, 32),
            "expected retained, aligned AR decoding",
        )
        i, blocks, angle, prefix, saved = self.pending
        self.pending = None
        require(noisy is blocks and rot is angle and plan is prefix and bank is saved,
                "changed decoder boundary")
        state, rk, rv, ok, bg, read = bank
        layout = shared.layout(m.cfg, ok, bg)
        # Match architecture.decoder.ar_denoise before the first causal layer.
        x = m.embed(F.pad(noisy[..., :-1], (1, 0), value=m.cfg.mask_id)) + plan
        h, mass = _Decode.apply(
            self, i, x, state, rk, rv, *rot, *layout, *self.engine.parameters
        )
        # The aligned head remains an ordinary operation in the segment.
        adjustment = m.copy_head.adjustment(h, read.recent, noisy, read)
        # The registered lexical student never consumes gain-supervision anchors.
        return torch.cat((h, adjustment), dim=-1), None, mass

    def visit(self, i, cut):
        self._live()
        if self.lease.forward_done:
            require(i in self.cache and i not in self.reused
                    and len(self.initial) == self.session.n, "unexpected checkpoint replay")
            if not self.reused:
                self._unchanged()
            h, mass, stamp = self.cache.pop(i)
            require((h._version, mass._version) == stamp, "modified saved decoder output")
            self.reused.add(i)
            return h, mass
        require(i == len(self.initial) and i not in self.initial, "out-of-order decoder")
        x, state, keys, values, cos, sin, ratio, present, blocked = (t.detach() for t in cut)
        h, mass = self.engine.initial(
            x, (cos, sin), _bank(state, keys, values, ratio, present, blocked)
        )
        require(h.shape == x.shape and mass.numel() == 1 and not h.requires_grad
                and not mass.requires_grad, "unexpected decoder result")
        self.cache[i] = h.detach(), mass.detach(), (h._version, mass._version)
        self.initial.add(i)
        return h, mass

    def derivative(self, i):
        self._live()
        require(self.lease.forward_done and i in self.reused and i not in self.backward,
                "derivative before reconstruction or repeated VJP")
        self.backward.add(i)

    def finish(self):
        self._unchanged()
        require(
            self.pending is None and not self.cache
            and self.initial == self.reused == self.backward == set(range(self.session.n)),
            "incomplete row of decoder replays",
        )

    def release(self):
        self.pending = None
        self.cache.clear()


@contextmanager
def _replace(module, **methods):
    """Only shadow instance methods during this lease. Restore on early stops."""
    require(all(name not in vars(module) and getattr(getattr(module, name), "__self__", None) is module
                for name in methods), "method already shadowed")
    installed = []
    try:
        for name, method in methods.items():
            setattr(module, name, method)
            installed.append(name)
        yield
        require(all(vars(module).get(k) is v for k, v in methods.items()), "binding changed")
    finally:
        for name in installed:
            delattr(module, name)


class Session:
    """Create after the last device move, state restore and DDP construction."""

    def __init__(self, net):
        req = _student(net)
        c = net.cfg
        require(req.arm == "D2" and (req.size, req.width) in (("tiny", 256), ("200m", 131072))
                and c.alignment and c.retrieval == "lexical" and c.supervision == "none"
                and c.decoder == "ar" and not c.hierarchy and c.adjusted is True
                and net._lease is None and not net._in_row and net.training,
                "expected fresh fixed-shape D2 candidate")
        self.net = net
        self.engine = Engine(net)
        self.segment = req.segment
        self.n = req.width // self.segment
        self.thread = get_ident()
        self.open = self.failed = False
        self._counts = dict(rows=0, initial=0, reused=0, backward=0)

    def counts(self):
        return self._counts.copy()

    @contextmanager
    def active(self):
        m = self.net
        require(not self.failed and not self.open and self.thread == get_ident()
                and m._lease is None and not m._in_row and torch.is_grad_enabled(),
                "overlapping or invalid decoder session")
        _student(m)
        original = m.one_row

        @contextmanager
        def row():
            require(self.open and not self.failed and get_ident() == self.thread, "expired adapter")
            self.engine.check()
            with original() as counts:
                tracker = _Row(self)
                try:
                    with _replace(m, prepare=tracker.prepare, denoise=tracker.denoise):
                        yield counts
                    tracker.finish()
                finally:
                    tracker.release()
            self.engine.check()
            self._counts["rows"] += 1
            for k in ("initial", "reused", "backward"):
                self._counts[k] += self.n

        self.open = True
        try:
            with _replace(m, one_row=row):
                yield self
                require(m._lease is None and not m._in_row, "escaped decoder row")
        except BaseException:
            self.failed = True
            raise
        finally:
            self.open = False
