"""Single-request F2 decode with the existing 131K lexical and neural clocks."""

from weakref import ref

import torch
from torch.nn import functional as F

from architecture.decoder import causal_layer
from incremental_ar.reader import _reserve
from read_time_131 import Session as Native, QueryView, check

__all__ = ["Session"]
_prefill = Native.__init__


def _precision():
    active = torch.is_autocast_enabled("cpu")
    check(
        not active or torch.get_autocast_dtype("cpu") == torch.bfloat16, "expected CPU FP32 or BF16"
    )
    return active, torch.is_inference_mode_enabled()


class _Local(QueryView):
    """Private view consumed only through F2.emit and F2.append."""

    def __init__(self, base, meter):
        view = base.net
        check(type(view) is QueryView and base.read is None, "expected fresh query view")
        super().__init__(view._net, view.n)
        self._base = ref(base)
        self._meter = meter
        self.clear()

    def clear(self):
        self._past = 0
        self._scratch = []
        self._mask = self._hidden = None
        self._meter["block_kv_bytes"] = 0

    def _advance(self, y, rot, plan, bank, slot):
        past = self._past
        check(past == 0 or past == slot, "nonconsecutive decoder slot")
        # When a prefix ends inside a block, score the known shifted history
        # through the first unknown position together. Never read y[slot].
        shifted = (
            F.pad(y[..., :slot], (1, 0), value=self.cfg.mask_id)
            if not past
            else y[..., slot - 1 : slot]
        )
        x = self.embed(shifted) + plan[:, :, past : slot + 1]
        angles = tuple(t[..., past : slot + 1, :] for t in rot)
        linear, history_k, history_v, valid, bg = bank[:5]
        n = valid.size(-1)
        if not past:
            self._mask = F.pad(valid, (0, 31), value=True)
        for i, layer in enumerate(self.body):
            if past:
                # Previously decoded local slots extend only the exact set.
                k, v = self._scratch[i]
                memory = (
                    linear,
                    k[..., : n + past, :],
                    v[..., : n + past, :],
                    self._mask[..., : n + past],
                    bg,
                )
            else:
                memory = bank[:5]
            x, (_, cur_k, cur_v, _), _ = causal_layer(layer, x, angles, memory)
            if slot < 31:
                if not past:
                    k, v = _reserve(history_k, cur_k, 31), _reserve(history_v, cur_v, 31)
                    self._scratch.append((k, v))
                k[..., n + past : n + slot + 1, :].copy_(cur_k)
                v[..., n + past : n + slot + 1, :].copy_(cur_v)
        if not past:
            size = sum(t.numel() * t.element_size() for pair in self._scratch for t in pair)
            self._meter["block_kv_bytes"] = size
            self._meter["block_kv_peak_bytes"] = max(self._meter["block_kv_peak_bytes"], size)
            self._meter["blocks"] += 1
        self._meter["body_positions_per_layer"] += slot + 1 - past
        self._past = slot + 1
        self._hidden = self.final(x[:, :, -1:])

    def denoise(self, noisy, t, rot, plan, bank):
        # Leave the historical F2 emission, pointer reduction, posterior odds
        # and acceptance order intact. Only the current hidden row is valid.
        base = self._base()
        check(
            base is not None
            and base.net is self
            and base.y is noisy
            and base.read is not None
            and all(a is b for a, b in zip(base.read[:3], (rot, plan, bank), strict=True))
            and not torch.is_grad_enabled()
            and len(bank) == 6,
            "expected one active F2 prediction",
        )
        slot = base.position % 32
        if slot + 1 != self._past:
            self._advance(noisy, rot, plan, bank, slot)
        # Slot-aware alignment and gate layers retain the native 32-row
        # layout. F2.emit selects exactly this slot for all returned terms.
        h = self._hidden.expand(-1, -1, 32, -1)
        address = bank[5]
        adjustment = self.copy_head.adjustment(h, address.recent, noisy, address)
        self._meter["pointer_positions"] += 32
        return torch.cat((h, adjustment), -1), None, None

    def logits(self, h):
        check(h.ndim == 2 and len(h) == 1, "expected one vocabulary row")
        result = self._net.logits(h)
        self._meter["vocab_positions"] += 1
        return result


class Session(Native):
    """Use the same eval-mode CPU F2, prefix, key and decision API as read_time_131."""

    def __init__(self, net, ids, key):
        self._mode = _precision()
        _prefill(self, net, ids, key)
        base = self.reader.base
        self.meter = dict(
            neural_prefix=base.position,
            lexical_prefix=self.index.position,
            queries_per_block=self.n,
            layers=len(net.body),
            blocks=0,
            commits=0,
            accepted=0,
            body_positions_per_layer=0,
            pointer_positions=0,
            vocab_positions=0,
            block_kv_bytes=0,
            block_kv_peak_bytes=0,
        )
        # The fresh request owns this adapter. The model and its methods
        # retain their identities, including the real query projection.
        base.net = _Local(base, self.meter)

    def _step(self, forced):
        check(_precision() == self._mode, "changed request precision or inference mode")
        check(
            type(self.reader.base.net.n) is int
            and self.reader.base.net.n == self.n == self.meter["queries_per_block"],
            "changed query count",
        )
        return super()._step(forced)

    def _append(self, token):
        base = self.reader.base
        check(base.net._past == 1 + base.position % 32, "acceptance before prediction")
        super()._append(token)
        self.meter["accepted"] += 1
        if base.position % 32 == 0:
            check(base.read is None, "incomplete clean commit")
            base.net.clear()
            self.meter["commits"] += 1
