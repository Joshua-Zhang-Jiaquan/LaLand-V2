"""Opt-in frozen D2 teacher. No training bindings, collectives or import-time device work."""

import os
from types import SimpleNamespace

import torch

from architecture import network
from decoder_unit.validate import policy
from teacher_cast import _Layer, _NAMES, _require, _witness

__all__ = ["Session"]
_CUT = 4096


def _check_device(d):
    _require(not torch.is_inference_mode_enabled() and torch.get_num_threads() == 1,
             "expected one host thread and versioned tensors")
    if d.type == "cpu":
        return
    _require(
        d.type == "cuda" and d.index == torch.cuda.current_device()
        and torch.cuda.current_stream(d) == torch.cuda.default_stream(d)
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_device_capability(d) == (9, 0)
        and "H100" in torch.cuda.get_device_name(d)
        and torch.cuda.is_bf16_supported(including_emulation=False),
        "expected the selected H100 and its idle default stream",
    )
    flags = dict(
        workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        fill=torch.utils.deterministic.fill_uninitialized_memory,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        tf32=torch.backends.cuda.matmul.allow_tf32,
        gemm=torch.get_float32_matmul_precision(),
    )
    _require(flags == policy(), "strict D2 policy required")
    return torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction


def _binding(net, d):
    params = _witness(net, d)
    c = net.cfg
    _require(net.table.max_norm is None and net.table.weight.shape == (c.vocab_size, c.embed_width)
             and net.projection.bias is None
             and net.projection.weight.shape == (c.d_model, c.embed_width),
             "unexpected embedding path")
    return params, tuple(id(m) for m in net.modules())


class Session:
    """One exclusive frozen teacher per worker. Use as a context manager outside updates.

    Call session(teacher, ids) under uncached BF16 autocast. CPU uses the same
    staging and arithmetic eagerly. capture=False selects that control on CUDA.
    A failed call poisons the session. Close and rebuild after any restore.
    """

    @torch.no_grad()
    def __init__(self, teacher, *, capture=None):
        p = next(teacher.parameters(), None) if isinstance(teacher, torch.nn.Module) else None
        _require(p is not None, "expected a frozen teacher")
        self._device = d = p.device
        self._policy = _check_device(d)
        self._net = teacher
        self._binding = _binding(teacher, d)
        if capture is None:
            capture = d.type == "cuda"
        _require(type(capture) is bool and (not capture or d.type == "cuda"),
                 "capture requires CUDA")
        self._capture_enabled = capture
        self._closed = self._failed = self._busy = False
        self._rows = self._cuts = 0
        self._graph = self._side = self._hidden = None
        c = teacher.cfg
        self._view = SimpleNamespace(
            encoder=[_Layer(layer) for layer in teacher.encoder],
            embed=teacher.embed, enc_norm=teacher.enc_norm, rotation=teacher.rotation,
        )
        for cached, source in zip(self._view.encoder, teacher.encoder, strict=True):
            cached.prepare(source)
        self._blocks = torch.zeros((1, _CUT // 32, 32), device=d, dtype=torch.long)
        # A length-one vector broadcasts without converting a device scalar to a host number.
        self._offset = torch.full((1,), _CUT, device=d, dtype=torch.long)
        shape = (1, 1, c.kv_heads, 2 * c.dh, c.dh + 1)
        self._past = tuple(torch.zeros(shape, device=d, dtype=torch.float32)
                           for _ in self._view.encoder)
        if capture:
            self._capture()
        self._addresses = self._storage()

    def _weights(self):
        for cached, layer in zip(self._view.encoder, self._net.encoder, strict=True):
            for name in _NAMES:
                yield getattr(cached, name).keywords["weight"], getattr(layer, name).weight

    def _storage(self):
        targets = [self._offset, self._blocks, *self._past, *(w for w, _ in self._weights())]
        if self._hidden is not None:
            targets.append(self._hidden)
        return tuple((id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, t.device)
                     for t in targets)

    def _encode(self, blocks, past, offset):
        view = self._view
        rot = view.rotation(blocks, offset)
        x, carry = network._encode(view, blocks, rot, past, offset, False, 0)
        _require(x.shape == (*blocks.shape, self._net.cfg.d_model) and x.dtype == torch.bfloat16
                 and x.device == self._device and not x.requires_grad,
                 "invalid BF16 encoder output")
        # Consume all input carries before publishing their replacements. The
        # first cut uses None throughout, preserving the original 128-entry scan.
        for dest, src in zip(self._past, carry, strict=True):
            _require(src.shape == dest.shape and src.dtype == dest.dtype
                     and src.device == self._device, "invalid FP32 carry")
            dest.copy_(src)
        return x.flatten(1, 2)

    def _continuation(self):
        return self._encode(self._blocks, self._past, self._offset)

    def _capture(self):
        # Generated zero blocks only. The real first cut overwrites all carry slots.
        d = self._device
        default = torch.cuda.default_stream(d)
        self._side = torch.cuda.Stream(device=d)
        self._graph = torch.cuda.CUDAGraph()
        self._side.wait_stream(default)
        try:
            with torch.cuda.stream(self._side), torch.autocast(
                "cuda", dtype=torch.bfloat16, cache_enabled=False
            ):
                for _ in range(3):
                    self._continuation()
                self._side.synchronize()
                with torch.cuda.graph(self._graph, stream=self._side):
                    self._hidden = self._continuation()
        finally:
            default.wait_stream(self._side)

    def _check(self, teacher):
        d = self._device
        _require(teacher is self._net and _check_device(d) == self._policy
                 and _binding(teacher, d) == self._binding
                 and self._storage() == self._addresses,
                 "teacher, precision or replay storage changed")
        _require(torch.is_autocast_enabled(d.type)
                 and torch.get_autocast_dtype(d.type) == torch.bfloat16
                 and not torch.is_autocast_cache_enabled(), "uncached BF16 autocast required")

    def _row(self, teacher, ids):
        self._check(teacher)
        d, c = self._device, teacher.cfg
        _require(type(ids) is torch.Tensor and ids.dtype == torch.long
                 and ids.device == d and ids.layout == torch.strided and ids.is_contiguous()
                 and not ids.is_inference() and ids.ndim == 2 and ids.size(0) == 1,
                 "expected a single contiguous versioned int64 row")
        width, version = ids.size(1), ids._version
        _require(width == 131072 if d.type == "cuda" else
                 2 * _CUT <= width <= c.max_seq and width % _CUT == 0,
                 "expected complete cuts at the registered width")
        valid = (ids.amin() >= 0) & (ids.amax() < c.text_vocab)
        if d.type == "cuda":
            torch._assert_async(valid, "invalid teacher IDs")
        else:
            _require(bool(valid), "invalid teacher IDs")

        # Refresh every row, matching teacher_cast's 80 conversions on the pilot.
        for payload, master in self._weights():
            payload.copy_(master)
        out = torch.empty((1, width, c.d_model), dtype=torch.bfloat16, device=d)
        blocks = ids[:, :_CUT].reshape_as(self._blocks)
        out[:, :_CUT].copy_(self._encode(blocks, [None] * len(self._past), 0))
        for start in range(_CUT, width, _CUT):
            self._blocks.copy_(ids[:, start:start + _CUT].reshape_as(self._blocks))
            self._offset.fill_(start)
            if self._capture_enabled:
                self._graph.replay()
                x = self._hidden
            else:
                x = self._continuation()
            # Preserve every cut before the next replay reuses graph-owned storage.
            out[:, start:start + _CUT].copy_(x)
        self._check(teacher)
        _require(version == ids._version, "teacher IDs changed during extraction")
        self._rows += 1
        self._cuts += width // _CUT - 1
        return out

    @torch.no_grad()
    def __call__(self, teacher, ids):
        _require(not (self._closed or self._failed or self._busy), "unavailable teacher session")
        self._busy = True
        try:
            return self._row(teacher, ids)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False

    def counts(self):
        """Completed rows and their work only, excluding setup, warmups and failures."""
        return dict(rows=self._rows, first=self._rows, continuations=self._cuts,
                    replays=self._cuts if self._capture_enabled else 0)

    def close(self):
        _require(not self._busy, "active teacher extraction")
        if not self._closed:
            if self._device.type == "cuda":
                torch.cuda.default_stream(self._device).synchronize()
            self._closed = True
            self._graph = self._side = self._hidden = None
            for cached in self._view.encoder:
                cached.release()
            self._view = self._net = self._blocks = self._offset = self._past = None

    def __enter__(self):
        _require(not (self._closed or self._failed or self._busy), "unavailable teacher session")
        return self

    def __exit__(self, *exc):
        self.close()
