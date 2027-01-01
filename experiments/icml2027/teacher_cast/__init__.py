"""Opt-in, one-row BF16 copies of a frozen teacher's encoder projections."""

from functools import partial
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

import model as block
from architecture import network, preset

__all__ = ["extract_teacher"]
_NAMES = ("qkv", "out", "gate_up", "down")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _config(teacher, device):
    if device.type == "cpu" and type(teacher) is network.Model:
        return preset("tiny")
    _require(type(teacher) is block.LaLaLanD, "unexpected teacher type")
    return block.tiny(True) if device.type == "cpu" else block.pilot(True)


def _witness(net, device):
    """Validate once per row boundary. No per-matmul guard or tensor hashing."""
    c = _config(net, device)
    _require(
        net.cfg == c and all(type(getattr(net.cfg, k)) is type(v) for k, v in vars(c).items())
        and type(net.encoder) is nn.ModuleList and len(net.encoder) == c.encoder_layers
        and type(net.table) is nn.Embedding and type(net.projection) is nn.Linear
        and type(net.enc_norm) is block.RMS
        and not {"rotation", "embed"}.intersection(vars(net)),
        "unexpected teacher configuration",
    )
    # Calling Layer.forward on a private view deliberately bypasses Module hooks.
    hooks = nn.modules.module
    _require(
        not hooks._global_forward_hooks and not hooks._global_forward_pre_hooks
        and all(not m.training and "forward" not in vars(m)
                and not m._forward_hooks and not m._forward_pre_hooks
                and getattr(m, "_compiled_call_impl", None) is None
                for m in net.modules()),
        "expected unmodified eval modules without forward hooks",
    )
    params = tuple(p for _, p in net.named_parameters(remove_duplicate=False))
    _require(
        all(type(p) is nn.Parameter and p.device == device and p.dtype == torch.float32
            and p.is_contiguous() and not p.is_inference() and not p.requires_grad
            and p.grad is None for p in params)
        and next(net.buffers(), None) is None,
        "expected frozen FP32 teacher on the row device",
    )
    d = c.d_model
    shapes = ((d + 2 * c.kv_heads * c.dh, d), (d, d), (2 * c.ffn, d), (d, c.ffn))
    storage = {p.untyped_storage().data_ptr() for p in params}
    _require(len(storage) == len(params), "tied teacher parameters")
    for layer in net.encoder:
        _require(
            type(layer) is block.Layer and layer.c == c
            and type(layer.pre) is type(layer.mid) is block.RMS,
            "unexpected encoder",
        )
        for name, shape in zip(_NAMES, shapes, strict=True):
            proj = getattr(layer, name)
            _require(
                type(proj) is nn.Linear and proj.bias is None
                and type(proj.weight) is nn.Parameter and proj.weight.shape == shape,
                "unexpected projection",
            )
    return tuple((id(p), p._version, p.data_ptr()) for p in params)


class _Layer:
    """Run the original encoder equations with four private bias-free linears."""

    __call__ = block.Layer.forward

    def __init__(self, layer):
        self.c, self.gamma = layer.c, layer.gamma
        self.pre, self.mid = layer.pre, layer.mid

    def prepare(self, layer):
        for name in _NAMES:
            master = getattr(layer, name).weight
            setattr(self, name, partial(F.linear, weight=master.detach().to(torch.bfloat16)))

    def release(self):
        for name in _NAMES:
            setattr(self, name, None)


@torch.no_grad()
def extract_teacher(teacher, ids):
    """Like architecture.extract_teacher, inside uncached BF16 autocast for one row.

    The caller owns an exclusive frozen teacher, the default device stream and
    the input. CPU supports tiny generated mirrors only. No student is touched.
    """
    _require(
        type(ids) is torch.Tensor and ids.ndim == 2 and ids.shape[0] == 1
        and ids.dtype == torch.long and ids.device.type in ("cpu", "cuda")
        and not ids.is_inference() and not torch.is_inference_mode_enabled(),
        "expected one versioned int64 training row",
    )
    device, width = ids.device, ids.size(1)
    _require(
        torch.is_autocast_enabled(device.type)
        and torch.get_autocast_dtype(device.type) == torch.bfloat16
        and not torch.is_autocast_cache_enabled(),
        "uncached BF16 autocast required",
    )
    if device.type == "cuda":
        _require(
            device.index == torch.cuda.current_device()
            and torch.cuda.current_stream(device) == torch.cuda.default_stream(device)
            and width in (131072, 262144, 524288),
            "expected the selected device, default stream and a registered long width",
        )
    before = _witness(teacher, device)
    version = ids._version
    c = teacher.cfg
    _require(0 < width <= c.max_seq and width % 32 == 0, "expected aligned row")
    valid = (ids.amin() >= 0) & (ids.amax() < c.text_vocab)
    if device.type == "cuda":
        torch._assert_async(valid, "invalid teacher IDs")
    else:
        _require(bool(valid), "invalid teacher IDs")

    # All routes, positions, cut boundaries, state carries, embedding and final
    # normalization come from the original extraction code. No module rebinding.
    view = SimpleNamespace(
        cfg=c, training=False, embed=teacher.embed, enc_norm=teacher.enc_norm,
        rotation=teacher.rotation, encoder=[_Layer(layer) for layer in teacher.encoder],
    )
    try:
        for cached, layer in zip(view.encoder, teacher.encoder, strict=True):
            cached.prepare(layer)
        target = network.extract_teacher(view, ids)
    finally:
        # Clear even partially initialized copies if a conversion or cut fails.
        for cached in view.encoder:
            cached.release()
    _require(ids._version == version and before == _witness(teacher, device),
             "teacher or IDs changed during extraction")
    _require(
        target.shape == (*ids.shape, c.d_model) and target.device == device
        and target.dtype == torch.bfloat16 and not target.requires_grad and not target.is_inference(),
        "unexpected detached teacher targets",
    )
    return target
