"""One immutable F2 model, one CPU inference request, no global module patches."""

from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from dual_greedy.f2 import F2
from restart_audit import check


def storage(x):
    return x.untyped_storage().data_ptr()


def view(x):
    return storage(x), x.storage_offset(), tuple(x.shape), tuple(x.stride())


class LinearCopies(TorchFunctionMode):
    """Intercept only autocast-eligible linear arguments in F2.emit."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.active = True
        self.copies = {}
        self.hits = 0
        self.masters = {}
        for name, p in net.named_parameters():
            check(
                p.device.type == "cpu" and not p.is_inference(),
                "need ordinary versioned CPU parameters",
            )
            if p.dtype == torch.float32:
                self.masters[storage(p)] = (name, p, p._version)
        self.validate()

    def validate(self):
        check(
            self.active
            and torch.is_inference_mode_enabled()
            and not any(m.training for m in self.net.modules())
            and torch.is_autocast_enabled("cpu")
            and torch.get_autocast_dtype("cpu") == torch.bfloat16
            and not torch.is_autocast_cache_enabled(),
            "require fresh eval-only BF16 inference",
        )
        for ptr, (name, original, version) in self.masters.items():
            check(
                original is self.net.get_parameter(name)
                and original._version == version
                and storage(original) == ptr
                and original.dtype == torch.float32,
                "changed model in active request",
            )

    def _convert(self, x):
        if x is None or x.dtype != torch.float32 or storage(x) not in self.masters:
            return x
        check(not x.is_neg() and not x.is_conj(), "unsupported parameter view")
        key = view(x)
        if key in self.copies:
            self.hits += 1
        else:
            self.copies[key] = x.to(dtype=torch.bfloat16)
        return self.copies[key]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear and torch.is_autocast_enabled("cpu"):
            x = args[0] if args else kwargs["input"]
            w = args[1] if len(args) >= 2 else kwargs["weight"]
            b = args[2] if len(args) >= 3 else kwargs.get("bias")
            if (
                torch.get_autocast_dtype("cpu") == torch.bfloat16
                and x.device.type == "cpu"
                and x.dtype in (torch.float32, torch.bfloat16)
            ):
                return func(x, self._convert(w), self._convert(b))
        return func(*args, **kwargs)

    def close(self):
        self.active = False
        self.copies.clear()


class _Emit(F2):
    def __init__(self, net, cache, observer):
        super().__init__(net)
        self.cache = cache
        self.observer = observer
        if observer is not None:
            self.net = observer.wrap(net)

    def emit(self):
        if self.cache is not None:
            self.cache.validate()
        with (
            self.observer.observe() if self.observer is not None else nullcontext(),
            self.cache if self.cache is not None else nullcontext(),
        ):
            return super().emit()


@contextmanager
def request(net, key, observer=None):
    """Caller must hold the model immutable for the entire synchronous request."""
    check(
        key in ("U", "T", "R") and not torch.is_autocast_enabled("cpu"),
        "unknown policy or nested CPU autocast",
    )
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=(key == "T")),
    ):
        cache = LinearCopies(net) if key == "R" else None
        try:
            if cache is None and observer is None:
                yield F2(net)
            else:
                yield _Emit(net, cache, observer)
            if cache is not None:
                cache.validate()
        finally:
            if cache is not None:
                cache.close()
