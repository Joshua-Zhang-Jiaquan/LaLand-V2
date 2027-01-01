"""Fixed-weight cycle-four state and pointer-bias interventions on a shared suffix."""

from math import isfinite

import torch
from torch.nn import functional as F

from cycle_four import model
from evaluation import development as dev
from iterative.reader import feedback_enabled

MODES = ("live", "state_only", "bias_only", "neither")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(net, seq, audit):
    _require(
        type(audit) is bool
        and torch.get_num_threads() == 1
        and dev.SUFFIX == 256
        and type(net) is model.previous.Model
        and net.cfg
        == model.preset(
            "H2" if net.cfg.hierarchy else "F2",
            "tiny" if net.cfg.d_model == 32 else "200m",
        )
        and type(net.refiner) is model.ResidualReader
        and net.refiner.cfg == net.cfg
        and type(net.copy_head) is model.previous.AlignedHead
        and feedback_enabled.get()
        and not any(m.training for m in net.modules())
        and all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in net.parameters()
        )
        and all(b.device.type == "cpu" for b in net.buffers()),
        "expected a single-thread eval-mode CPU FP32 cycle-four F2 or H2",
    )
    _require(
        isinstance(seq, torch.Tensor)
        and seq.dtype == torch.long
        and seq.device.type == "cpu"
        and seq.shape in ((1, 4096), (1, 16384))
        and bool((seq >= 0).all())
        and bool((seq < net.cfg.text_vocab).all()),
        "expected one 4K or 16K sequence of valid CPU text IDs",
    )


def _state(net, x, rot, plan, bank, corrected, original):
    # The decoder uses bank[:5]. Alignment sees IDs, validity and recent text.
    # Only the final copy mixture reads the bias. Keep the canonical 64-slot
    # projections and cross-entropy order, including duplicate-ID grouping.
    h, _, _ = net.denoise(x, x.new_ones(x.shape[:2]), rot, plan, bank)
    offsets = torch.arange(x.numel(), device=x.device).view_as(x)
    losses = ([], [], [])
    for start in range(0, x.numel(), 64):
        selected = (offsets >= start) & (offsets < start + 64)
        y = x[selected]
        raw = net.logits(h[selected])
        for costs, address in zip(losses[:2], (corrected, original), strict=True):
            costs.append(
                F.cross_entropy(
                    net.copy_head.combine(raw, h, address, selected),
                    y,
                    reduction="none",
                )
            )
        losses[2].append(F.cross_entropy(raw, y, reduction="none"))
        del raw
    return tuple(torch.cat(v).view_as(x).mean((1, 2)).item() for v in losses)


def _shared(net, seq):
    offset = seq.size(1) - dev.SUFFIX
    past = net.commit(seq[:, :offset])
    x = seq[:, offset:].reshape(1, -1, 32)
    rot = net.rotation(x, offset)
    plan, bank, pages, _, _ = net.prepare(x, rot, False, False, past)
    first, base, other, _, _ = net.prepare(
        x, rot, False, False, past, diagnostics={"no_feedback": True}
    )
    read, prior = bank[5], base[5]
    _require(
        type(read) is type(prior) is model.previous.Address
        and torch.equal(pages, other)
        and all(torch.equal(a, b) for a, b in zip(bank[:5], base[:5], strict=True))
        and all(
            torch.equal(getattr(read, k), getattr(prior, k))
            for k in ("ids", "keys", "valid", "recent")
        ),
        "feedback bypass changed the memory or ordered addresses",
    )
    live, state, on = _state(net, x, rot, plan, bank, read, prior)
    bias, neither, off = _state(net, x, rot, first, base, read, prior)
    scores = dict(
        live=live,
        state_only=state,
        bias_only=bias,
        neither=neither,
        live_no_pointer=on,
        state_only_no_pointer=on,
        bias_only_no_pointer=off,
        neither_no_pointer=off,
    )
    return scores, (plan, read.bias, first, prior.bias)


def _reference(net, seq, mode, expected):
    """Rebuild the entire prefix and isolate the first read by rounds, independently."""
    if mode == "live":
        return dev.score_suffix(net, seq, head_off=True)[0]
    calls = 0

    def select(reader, inputs, result):
        nonlocal calls
        calls += 1
        _require(
            len(inputs) == 8 and inputs[-2:] == (None, None) and feedback_enabled.get(),
            "unexpected residual reader call",
        )
        (plan, bias), *rest = result
        (first, prior), *_ = reader.forward(*inputs[:-1], rounds=1)
        _require(
            all(
                torch.equal(a, b)
                for a, b in zip((plan, bias, first, prior), expected, strict=True)
            ),
            "shared preparation or no_feedback differs from the direct reader",
        )
        return (
            (
                plan if mode == "state_only" else first,
                bias if mode == "bias_only" else prior,
            ),
            *rest,
        )

    handle = net.refiner.register_forward_hook(select)
    try:
        row = dev.score_suffix(net, seq, head_off=True)[0]
        _require(calls == 1, "expected exactly one suffix refiner invocation")
        return row
    finally:
        handle.remove()


@torch.inference_mode()
def measure(net, seq, *, audit=False):
    """Return eight float mean NLLs for one CPU long [1,4096] or [1,16384].

    Pass an eval-mode native F2/H2 under one CPU thread. Each MODES key
    also has a _no_pointer counterpart. Audit replays four fresh histories
    through dev.score_suffix and requires exact agreement on all eight means.
    Use an exclusive model during audit because it briefly installs a hook.
    """
    _check(net, seq, audit)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        scores, expected = _shared(net, seq)
        _require(
            all(isfinite(v) and v >= 0 for v in scores.values()), "invalid suffix NLL"
        )
        if audit:
            direct = {}
            for mode in MODES:
                row = _reference(net, seq, mode, expected)
                direct[mode] = row["nll"]
                direct[mode + "_no_pointer"] = row["head_off_nll"]
            _require(
                direct["live_no_pointer"] == direct["state_only_no_pointer"]
                and direct["bias_only_no_pointer"] == direct["neither_no_pointer"],
                "pointer bias leaked into vocabulary-only scores",
            )
            _require(
                scores == direct, "shared scores differ from direct suffix scoring"
            )
        return scores
