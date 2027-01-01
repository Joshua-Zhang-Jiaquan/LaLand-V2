"""CPU endpoint scoring with one native predictive query per block."""

from math import isfinite

import torch
from torch.nn import functional as F

from cycle_four import model
from cycle_two.reader import Reader
from evaluation import development as dev
from iterative.reader import feedback_enabled


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _check(net, rounds):
    _require(type(net) is model.previous.Model, "expected a native cycle-four model")
    family = "H" if net.cfg.hierarchy else "F"
    size = "tiny" if net.cfg.d_model == 32 else "200m"
    _require(
        torch.get_num_threads() == 1 and dev.SUFFIX == 256 and feedback_enabled.get()
        and net.cfg == model.preset(family + str(rounds), size)
        and type(net.refiner) is (Reader if rounds == 1 else model.ResidualReader)
        and net.refiner.cfg == net.cfg and type(net.copy_head) is model.previous.AlignedHead
        and not any(m.training for m in net.modules())
        and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in net.parameters())
        and all(b.device.type == "cpu" for b in net.buffers()),
        "wrong reader, configuration, precision, device or evaluation mode",
    )
    return family, size


def as_single(net):
    """Construct F1/H1 at F2/H2 weights. Treat both models as read-only.

    The view shares parameter storage, with distinct non-trainable wrappers.
    Only buffers outside the state dict require explicit materialization.
    """
    family, size = _check(net, 2)
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        single = model.make(family + "1", size).eval().requires_grad_(False)
    state = net.state_dict()
    _require(tuple(state) == tuple(single.state_dict()), "changed state inventory")
    single.load_state_dict(state, strict=True, assign=True)
    for name, p in net.named_parameters():
        q = single.get_parameter(name)
        _require(q is not p and not q.requires_grad and q.data_ptr() == p.data_ptr(),
                 "unexpected parameter mapping")
    src = dict(net.named_buffers(remove_duplicate=False))
    dst = dict(single.named_buffers(remove_duplicate=False))
    _require(src.keys() == dst.keys(), "changed buffer inventory")
    for key, old in src.items():
        _require(dst[key].shape == old.shape and dst[key].dtype == old.dtype, "changed buffer")
        if key not in state:
            parent, _, name = key.rpartition(".")
            setattr(single.get_submodule(parent), name, old.detach().clone())
        new = single.get_buffer(key)
        _require(new.device.type == "cpu" and torch.equal(new, old), "unmapped buffer")
    _check(single, 1)
    return single


def _direct(net, seq):
    """One fresh prefix and one proposal shared by both 64-slot CE paths."""
    offset = seq.size(1) - dev.SUFFIX
    past = net.commit(seq[:, :offset])
    x = seq[:, offset:].reshape(1, 8, 32)
    rot = net.rotation(x, offset)
    plan, bank, pages, _, _ = net.prepare(x, rot, False, False, past)
    latest = (offset // 16 - 1) + 2 * torch.arange(8, device=x.device)
    _require(
        type(bank[5]) is model.previous.Address and pages.shape == (1, 8, 2)
        and bool(((pages >= 0) & (pages < latest[:, None])).all())
        and bool((pages[..., 0] != pages[..., 1]).all()),
        "expected two distinct earlier lexical pages",
    )
    h, _, _ = net.denoise(x, x.new_ones(x.shape[:2]), rot, plan, bank)
    slots = torch.arange(x.numel(), device=x.device).view_as(x)
    mixed, plain = [], []
    for start in range(0, x.numel(), 64):
        selected = (slots >= start) & (slots < start + 64)
        raw = net.logits(h[selected])
        y = x[selected]
        mixed.append(F.cross_entropy(
            net.copy_head.combine(raw, h, bank[5], selected), y, reduction="none"
        ))
        plain.append(F.cross_entropy(raw, y, reduction="none"))
        del raw
    return tuple(torch.cat(v).view_as(x).mean((1, 2)).item() for v in (mixed, plain))


@torch.inference_mode()
def measure(net, seq, *, audit=False):
    """Return native pointer and vocabulary mean NLLs on the final 256 tokens."""
    _check(net, 1)
    _require(
        type(audit) is bool and isinstance(seq, torch.Tensor) and seq.dtype == torch.long
        and seq.device.type == "cpu" and seq.shape in ((1, 4096), (1, 16384))
        and bool((seq >= 0).all()) and bool((seq < net.cfg.text_vocab).all()),
        "expected one valid 4K or 16K CPU row and a boolean audit flag",
    )
    calls = []
    handle = None
    if audit:
        handle = net.refiner.query.register_forward_hook(
            lambda layer, args, out: calls.append(tuple(out.shape[:3]))
        )
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            row = dev.score_suffix(net, seq, head_off=True)[0]
            scores = row["nll"], row["head_off_nll"]
            _require(all(isfinite(v) and v >= 0 for v in scores), "invalid NLL")
            if audit:
                _require(calls == [(1, 8, 32)], "unexpected native query count")
                _require(scores == _direct(net, seq), "independent CE mismatch")
                _require(calls == [(1, 8, 32)] * 2, "unexpected replay query count")
            return dict(one=scores[0], one_no_pointer=scores[1])
    finally:
        if handle is not None:
            handle.remove()
