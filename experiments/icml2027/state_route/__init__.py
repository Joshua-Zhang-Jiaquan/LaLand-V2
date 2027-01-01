"""Opt-in lexical replay for one state_device training row."""

from contextlib import contextmanager
from itertools import chain
from types import FunctionType, MethodType, SimpleNamespace

import torch

from architecture import network
from confirmation_training.binding import bind
from cycle_three import model as aligned
import state_device
from stream_cast.candidate import identity, require
from .plan import Cache

__all__ = ["row_scope"]


def _prepare(net, row):
    """Keep both Address wrappers and bind only the bottom lexical lookup privately."""
    require(
        "prepare" not in vars(net)
        and net.prepare.__func__ is aligned.Model.prepare
        and super(aligned.Model, net).prepare.__func__ is aligned.prior.Model.prepare
        and super(aligned.prior.Model, net).prepare.__func__ is network.Model.prepare,
        "changed or nested prepare chain",
    )
    call = MethodType(bind(network.Model.prepare, lexical=row), net)
    # The wrappers close over __class__, which the simple bind helper forbids.
    # Keep their bytecode, defaults and closure. Their only super call delegates
    # prepare to the preceding private method instead of the original class.
    for owner in (aligned.prior.Model, aligned.Model):
        fn = owner.prepare
        require(
            fn.__code__.co_freevars == ("__class__",)
            and fn.__closure__[0].cell_contents is owner
            and "super" in fn.__code__.co_names
            and "super" not in fn.__globals__,
            "changed aligned wrapper",
        )
        parent = SimpleNamespace(prepare=call)
        local = FunctionType(
            fn.__code__,
            {**fn.__globals__, "super": lambda parent=parent: parent},
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        local.__kwdefaults__ = fn.__kwdefaults__
        call = MethodType(local, net)
    return call


def _model(net):
    return tuple(
        (name, id(x), identity(x), x.requires_grad)
        for name, x in chain(net.named_parameters(), net.named_buffers())
    )


class _Row:
    def __init__(self, net, source):
        self.net = net
        self.req = state_device._student(net)
        self.lease = net._lease
        self.cfg = net.cfg
        require(
            net._in_row
            and net.training
            and torch.is_grad_enabled()
            and self.lease is not None
            and not self.lease.entered
            and self.cfg.retrieval == "lexical"
            and self.cfg.supervision == "none"
            and self.cfg.archive == "device"
            and type(source) is torch.Tensor
            and source.device == self.req.device
            and source.shape == (1, self.req.width),
            "expected a fresh device scope with one matching lexical row",
        )
        self.cache = Cache(source, self.cfg.text_vocab, self.req.segment)
        self.state = _model(net)
        self.started = False

    def check(self):
        self.cache.check()
        self.lease.check(self.net)
        state_device.current(self.req.device)
        require(
            self.net._in_row
            and self.net._candidate is self.req
            and self.net._lease is self.lease
            and self.net.cfg is self.cfg,
            "changed lexical owner or lease",
        )

    def check_model(self):
        require(
            state_device._student(self.net) is self.req and _model(self.net) == self.state,
            "changed parameters or buffers within row",
        )

    def begin(self, owner, args, kwargs):
        self.check()
        ids = args[0] if args else kwargs.get("ids")
        require(
            owner is self.net
            and not self.started
            and not self.lease.entered
            and ids is self.cache.source,
            "expected exactly the scoped input row",
        )
        self.check_model()
        require(
            all(
                x.untyped_storage().data_ptr() != ids.data_ptr()
                for x in chain(owner.parameters(), owner.buffers())
            ),
            "input aliases a student tensor",
        )
        self.started = True

    def lookup(self, *args, **kwargs):
        self.check()
        replay = self.lease.forward_done
        require(
            self.started
            and self.lease.entered
            and torch.is_grad_enabled()
            and self.lease.ce_backward is replay
            and self.lease.counts.backward == 0,
            "lexical lookup outside the row forward or first backward",
        )
        if replay and self.cache.counts.replay == 0:
            self.check_model()
        return self.cache.lookup(replay, *args, **kwargs)

    def finish(self):
        self.check()
        self.check_model()
        require(
            self.started
            and self.lease.forward_done
            and self.lease.ce_backward
            and self.lease.counts.backward == 1,
            "missing complete forward and backward",
        )
        self.cache.finish()


@contextmanager
def row_scope(net, ids):
    """Enter after state_device.row_scope on the same unwrapped student. Exit after backward."""
    row = _Row(net, ids)
    try:
        call = _prepare(net, row)
        hook = net.register_forward_pre_hook(row.begin, with_kwargs=True)
        try:
            net.prepare = call
            yield row.cache.counts
            require(net.prepare is call, "replaced lexical method")
            row.finish()
        finally:
            hook.remove()
            if "prepare" in vars(net):
                del net.prepare
    finally:
        row.cache.close()
