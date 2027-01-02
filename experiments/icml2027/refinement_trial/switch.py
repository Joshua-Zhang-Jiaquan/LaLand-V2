"""Count real residual queries in an isolated, frozen F2 CPU inference call."""

from contextlib import contextmanager

import torch

from cycle_four.model import ResidualReader, preset
from iterative.reader import feedback_enabled

MODES = ("intact", "single", "disabled")


def _require(flag, reason):
    if not flag:
        raise ValueError(reason)


def _versions(net):
    return tuple((name, id(t), t.data_ptr(), t._version) for name, t in
                 (*net.named_parameters(), *net.named_buffers()))


class _View:
    def __init__(self, model, mode):
        self._model = model
        self._mode = mode
        self._active = True
        self._sizes = []
        self._observed = []
        self._current = None

    def __getattr__(self, name):
        return getattr(self._model, name)

    def prepare(self, blocks, rot, ck, training_labels, past):
        """Intercept only the same five-argument prepare call used in the trace."""
        _require(self._active and not ck and not training_labels and not torch.is_grad_enabled()
                 and blocks.ndim == 3 and blocks.size(0) == 1 and blocks.size(2) == 32
                 and blocks.size(1) > 0, "invalid causal preparation")
        self._sizes.append(blocks.numel())
        args = blocks, rot, ck, training_labels, past
        if self._mode == "intact":
            return self._model.prepare(*args)
        diag = {"rounds": 1} if self._mode == "single" else {"no_feedback": True}
        return self._model.prepare(*args, diagnostics=diag)

    def _before(self, module, args):
        _require(self._active and self._current is None and len(args) == 8
                 and args[6] is None and args[7] == (1 if self._mode == "single" else None)
                 and feedback_enabled.get() is (self._mode != "disabled")
                 and len(self._sizes) == len(self._observed) + 1,
                 "unexpected refiner call")
        self._current = 0

    def _projected(self, module, args, output):
        _require(self._active and self._current is not None and len(args) == 1
                 and args[0].shape[:-1] == output.shape[:-1],
                 "unbound query projection")
        self._current += 1

    def _after(self, module, args, output):
        _require(self._current == (2 if self._mode == "intact" else 1),
                 "wrong query count in a refiner call")
        self._observed.append(self._current)
        self._current = None

    def receipt(self):
        _require(not self._active and self._current is None and self._sizes
                 and len(self._observed) == len(self._sizes), "incomplete pass")
        return dict(mode=self._mode, calls=len(self._sizes), query_calls=sum(self._observed),
                    blocks=sum(self._sizes) // 32)


def _parts(width, check):
    _require(type(width) is int and width in (4096, 16384) and type(check) is bool,
             "unsupported trace")
    prompt = width - 256
    return tuple(min(prompt - i, 1024) for i in range(0, prompt, 1024)) + (256,) * (1 + check)


def validate(witness, mode, width, *, check=True):
    """The terminal future-mutation probe adds one extra 256-position preparation."""
    _require(mode in MODES and type(witness) is dict, "invalid trace receipt")
    parts = _parts(width, check)
    expected = dict(mode=mode, calls=len(parts), query_calls=len(parts) * (2 if mode == "intact" else 1),
                    blocks=sum(parts) // 32)
    _require(witness == expected and all(type(witness[k]) is type(v) for k, v in expected.items()),
             "unexpected query receipt")


@contextmanager
def capture(net, mode, width, *, check=True):
    """Count every preparation, including the optional alternate causal suffix."""
    expected = _parts(width, check)
    _require(mode in MODES and not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
             and feedback_enabled.get() and type(net.refiner) is ResidualReader
             and net.cfg in (preset("F2", "200m"), preset("F2", "tiny"))
             and net.refiner.cfg == net.cfg
             and all(not m.training for m in net.modules())
             and all(not p.requires_grad and p.device.type == "cpu" for p in net.parameters())
             and all(t.device.type == "cpu" for t in net.buffers()),
             "expected frozen CPU F2 under no_grad")
    refiner = net.refiner
    _require(not any(m._forward_hooks or m._forward_pre_hooks
                     for m in (refiner, refiner.query)), "already observed")
    before = _versions(net)
    view = _View(net, mode)
    hooks = []
    try:
        hooks.append(refiner.register_forward_pre_hook(view._before))
        hooks.append(refiner.query.register_forward_hook(view._projected))
        hooks.append(refiner.register_forward_hook(view._after))
        yield view
    finally:
        view._active = False
        for handle in reversed(hooks):
            handle.remove()
        _require(_versions(net) == before and feedback_enabled.get(), "model or feedback changed")
    _require(tuple(view._sizes) == expected, "incorrect input segments")
    validate(view.receipt(), mode, width, check=check)
