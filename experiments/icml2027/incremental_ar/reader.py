"""Evaluate each autoregressive body position once, keeping the 32-slot plan fixed."""

import torch
from torch.nn import functional as F

from architecture.decoder import causal_layer
from cycle_three.model import Model


def _reserve(history, active, slots):
    """Per-layer scratch. Keep the native concatenation dtype even at an empty prefix."""
    n = history.size(-2)
    cache = torch.empty(
        (*history.shape[:-2], n + slots, history.size(-1)),
        device=active.device,
        dtype=torch.promote_types(active.dtype, history.dtype),
    )
    cache[..., :n, :].copy_(history)
    return cache


def _score(model, h, y, bank, slot):
    # Shift, gate and alignment parameters are slot-specific. Broadcast the
    # current hidden vector only across these cheap row-wise heads; the decoder
    # and vocabulary projection each see exactly the requested new slots.
    h = model.final(h[:, :, -1:])
    if len(bank) == 5:
        return model.logits(h[:, 0, 0])
    hidden = h.expand(-1, -1, 32, -1)
    read = bank[5]
    if hasattr(read, "recent"):
        adjustment = model.copy_head.adjustment(hidden, read.recent, y, read)
        hidden = torch.cat((hidden, adjustment), -1)
    return model.score_slots(hidden, bank, (slice(None), 0, slot))


@torch.no_grad()
def decode(
    model,
    state,
    *,
    prefix=None,
    seed=42,
    diagnostics=None,
    stop=32,
    return_state=False,
    observer=None,
):
    """Greedy block or shorter probe. Return first scores, tokens, pages, mass, [carry].

    'stop' counts any visible prefix. A partial block cannot be committed.
    The optional observer receives the current slot index and vocabulary scores
    after each prediction. Use it only for read-only numerical checks.
    """
    c = model.cfg
    if (
        model.training
        or not isinstance(getattr(model, "_native_reader", model), Model)
        or c.decoder != "ar"
        or c.block_size != 32
        or c.location != "local"
        or not c.alignment
    ):
        raise ValueError(
            "expected an eval-mode aligned AR reader with block-local refinement"
        )
    device = model.bos.device
    if prefix is not None:
        if (
            not isinstance(prefix, torch.Tensor)
            or prefix.ndim not in (1, 2)
            or prefix.dtype != torch.long
        ):
            raise ValueError("prefix must contain long token IDs")
        prefix = prefix.to(device)
        if prefix.ndim == 1:
            prefix = prefix[None]
        if ((prefix < 0) | (prefix >= c.text_vocab)).any():
            raise ValueError("prefix contains invalid text")
    b = len(state.last) if state is not None else (1 if prefix is None else len(prefix))
    offset = 0 if state is None else state.keys.size(1) * 16
    start = 0 if prefix is None else prefix.size(1)
    if (
        b < 1
        or (prefix is not None and len(prefix) != b)
        or type(stop) is not int
        or not 0 <= start < stop <= 32
        or offset + 32 > c.max_seq
        or type(return_state) is not bool
        or (return_state and stop != 32)
    ):
        raise ValueError("invalid block, prefix, capacity or commit")
    y = torch.full((b, 1, 32), c.mask_id, dtype=torch.long, device=device)
    if start:
        y[:, 0, :start] = prefix
    rot = model.rotation(y, offset)
    plan, bank, pages, _, proposal = model.prepare(
        y, rot, False, False, state, diagnostics=diagnostics, seeds=seed, read_only=True
    )
    linear, history_k, history_v, valid, bg = bank[:5]
    n = valid.size(-1)
    mask = F.pad(valid, (0, 32), value=True)
    scratch = []
    mass = []
    for slot in range(start, stop):
        # Slot zero is the learned boundary. For a clamped prefix evaluate all
        # shifted inputs through its first unknown token in one causal call.
        past = 0 if slot == start else slot
        visible = (
            F.pad(y[..., :slot], (1, 0), value=c.mask_id)
            if past == 0
            else y[..., slot - 1 : slot]
        )
        x = model.embed(visible) + plan[:, :, past : slot + 1]
        angles = tuple(t[..., past : slot + 1, :] for t in rot)
        for i, layer in enumerate(model.body):
            if past:
                k, v = scratch[i]
                # The native layer adds its current causal triangle. Already
                # decoded local keys extend the exact set only, never linear mass.
                memory = (
                    linear,
                    k[..., : n + past, :],
                    v[..., : n + past, :],
                    mask[..., : n + past],
                    bg,
                )
            else:
                memory = bank[:5]
            x, (_, current_k, current_v, _), frac = causal_layer(
                layer, x, angles, memory
            )
            if slot + 1 < stop:
                if not past:
                    k = _reserve(history_k, current_k, stop - 1)
                    v = _reserve(history_v, current_v, stop - 1)
                    scratch.append((k, v))
                k[..., n + past : n + slot + 1, :].copy_(current_k)
                v[..., n + past : n + slot + 1, :].copy_(current_v)
        mass.append(frac * (slot + 1 - past))
        scores = _score(model, x, y, bank, slot)
        if slot == start:
            first = scores
        y[:, 0, slot] = scores.argmax(-1)
        if observer is not None:
            observer(slot, scores)
    # Native AR returns the last layer's fraction averaged over all scored
    # positions of the final block. The prefill already scored the prefix.
    meter = getattr(model, "meter", None)
    if diagnostics is not None:
        meter = diagnostics.get("meter", meter)
    if isinstance(meter, dict):
        cache_bytes = sum(
            t.numel() * t.element_size() for pair in scratch for t in pair
        )
        meter["block_kv_peak_bytes"] = max(
            meter.get("block_kv_peak_bytes", 0), cache_bytes
        )
        meter["body_positions_per_layer"] = (
            meter.get("body_positions_per_layer", 0) + b * stop
        )
        meter["vocab_positions"] = meter.get("vocab_positions", 0) + b * (stop - start)
    outputs = (first, y[:, 0, :stop], pages[:, 0], torch.stack(mass).sum() / stop)
    if return_state:
        committed = model.prepare(
            y,
            rot,
            False,
            False,
            state,
            True,
            seeds=seed,
            prepared_latent=proposal.proposals,
        )
        return (*outputs, committed)
    return outputs


class Incremental:
    """Inference view for the native serving and meter interfaces. Read-only weights."""

    def __init__(self, model):
        if not isinstance(model, Model) or model.training:
            raise ValueError("supply a frozen eval-mode aligned reader")
        self._native_reader = model

    def __getattr__(self, key):
        return getattr(self._native_reader, key)

    def eval(self):
        self._native_reader.eval()
        return self

    # The replay meter calls type(proxy.model).commit(proxy,...). Preserve
    # its self.prepare dispatch so archive and retrieval counters stay live.
    commit = Model.commit

    @torch.no_grad()
    def predict(
        self,
        state,
        greedy=True,
        seed=42,
        generate=True,
        diagnostics=None,
        prefix=None,
        return_state=False,
    ):
        if self.training:
            raise ValueError("reader left eval mode")
        if not greedy or not generate:
            # The native first-score interface also returns a diagnostic mass
            # over the remaining masked slots. Keep that exact definition.
            return Model.predict(
                self,
                state,
                greedy=greedy,
                seed=seed,
                generate=generate,
                diagnostics=diagnostics,
                prefix=prefix,
                return_state=return_state,
            )
        return decode(
            self,
            state,
            seed=seed,
            prefix=prefix,
            diagnostics=diagnostics,
            return_state=return_state,
        )
