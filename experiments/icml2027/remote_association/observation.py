"""Single-pair intervention. No model loading, archive access or persistent state."""

from hashlib import sha256
from math import sqrt

import numpy as np
import torch
from torch.nn import functional as F

import model as block
from architecture import archive, lexical
from cycle_four import model
from donor_65.members import require
from donor_65.score import read
from matched_remote import GUARD, LENGTH, SHORT, TARGETS
from scope_pages import pairs
from source_far.observation import ObserveZero, differences
from window_gain import digest


_EDIT = 3 * 32 + 11


def factor(state, count):
    """FP64 numerator change and per-head value mean of an FP32 additive state."""
    require(
        type(count) is int
        and 0 < count <= LENGTH
        and count % 16 == 0
        and type(state) is torch.Tensor
        and state.device.type == "cpu"
        and state.dtype == torch.float32
        and state.layout == torch.strided
        and state.ndim == 5
        and state.shape[:2] == (1, 1)
        and state.size(2) > 0
        and state.size(-2) == 2 * (state.size(-1) - 1) > 0
        and torch.isfinite(state).all(),
        "expected one nonempty FP32 page accumulator",
    )
    v, z = state[..., :-1].double(), state[..., -1:].double()
    d = v.size(-1)
    # phi concatenates positive and negative softmax features of equal total mass.
    # The appended constant 1 in the *value* writes the final mass column.
    require(
        (z > 0).all()
        and all(
            ((half.sum(-2) / (count * sqrt(d / 2)) - 1).abs() <= 1e-5).all()
            for half in z.split(d, -2)
        ),
        "incorrect opening feature mass",
    )
    mean = v.sum(-2, keepdim=True) / z.sum(-2, keepdim=True)
    delta = z * mean - v
    require(
        (delta.sum(-2).abs() <= 1e-12 * v.abs().sum(-2).clamp_min(1)).all(),
        "changed value marginal",
    )
    return delta, mean


def _patch(prefix, delta):
    """The opening is present in both accumulators. Replacing it cannot change later writes."""
    require(
        prefix.history is None
        and prefix.delay is None
        and prefix.latent is None
        and delta.shape == prefix.full[..., :-1].shape == prefix.prior[..., :-1].shape
        and delta.dtype == torch.float64
        and delta.device.type == "cpu",
        "expected the additive writer with no persistent latent",
    )

    def change(state):
        updated = state.clone()
        updated[..., :-1] = (state[..., :-1].double() + delta).float()
        require(
            torch.equal(updated[..., -1], state[..., -1])
            and torch.isfinite(updated).all(),
            "nonfinite update or changed mass",
        )
        return updated

    return prefix._replace(prior=change(prefix.prior), full=change(prefix.full))


def _rebuild(prefix, cut, old):
    """Reconstruct the opening from the fresh direct prefill's archived KV pages."""
    require(prefix.keys.start == prefix.values.start == 0, "missing historical pages")
    state = torch.zeros_like(old)
    values = torch.zeros_like(old[..., :-1].double().sum(-2, keepdim=True))
    magnitude = torch.zeros_like(values)
    used = 0
    for k, v in zip(prefix.keys.chunks, prefix.values.chunks, strict=True):
        # Reproduce the 4096-ID FP32 scan boundaries after archive merging.
        for keys, vals in zip(k.split(256, 1), v.split(256, 1), strict=True):
            require(keys.size(1) == vals.size(1) == 256, "misaligned opening")
            writes = block.state_of(keys, vals)
            state = torch.cat((state, writes), 1).cumsum(1)[:, -1:].clone()
            values += vals.double().sum((1, 3), keepdim=True)
            magnitude += vals.double().abs().sum((1, 3), keepdim=True)
            used += 4096
            if used == cut:
                require(torch.equal(state, old), "opening reconstruction drift")
                delta, mean = factor(state, cut)
                require(
                    (
                        (mean * cut - values).abs() <= 1e-5 * magnitude.clamp_min(1)
                    ).all(),
                    "changed per-head value mean",
                )
                return delta
    raise ValueError("incomplete opening")


def _routes(net, view, prefix, offset):
    """Build global and translated recent addresses before forcing the latter."""
    width = view.size(1)
    pos = torch.arange(width - TARGETS, width, 32) // 16
    fresh = view[:, -TARGETS:].reshape(1, -1, 16).int()
    ranked, _ = lexical.lookup(
        fresh,
        pos,
        prefix.keys.size(1),
        prefix.index,
        archive.Pages.append(prefix.copy_ids, fresh),
        1,
        text_vocab=net.cfg.text_vocab,
    )
    full, local = pairs(ranked, pos, start=offset // 16)
    require((16 * local >= offset).all(), "nonlocal exact page")
    return full, local


def _off(net, view, prefix, offset, routes, *, audit=False):
    """Historical 64-slot vocabulary tiles with no call to the pointer distribution."""
    global_ids, local = routes
    labels = view[:, -TARGETS:].reshape(1, 8, 32)
    cursor = view.size(1) - TARGETS
    pos = torch.arange(cursor, view.size(1), 32) // 16
    diag = {"force": local}
    rot = net.rotation(labels, cursor)
    plan, bank, chosen, _, carry = net.prepare(
        labels, rot, False, False, prefix, diagnostics=diag
    )
    ranked, recent = pairs(diag["candidates"], pos, start=offset // 16)
    exact = torch.cat(((pos - 1)[None, :, None], chosen), -1)
    require(
        torch.equal(global_ids, ranked)
        and torch.equal(recent, local)
        and torch.equal(chosen, local)
        and (16 * exact >= offset).all()
        and bank[3].all()
        and torch.equal(bank[1], carry.keys.token_read(exact))
        and torch.equal(bank[2], carry.values.token_read(exact))
        and torch.equal(bank[4], (pos[None] - 3) * 16)
        and (bank[0][..., -1] > 0).all(),
        "incorrect routing, exact bank or count",
    )
    hidden, _, mass = net.denoise(labels, labels.new_ones((1, 8)), rot, plan, bank)
    require(
        torch.isfinite(mass).all() and torch.isfinite(hidden).all(), "invalid decoder"
    )
    indices = torch.arange(TARGETS).reshape_as(labels)
    evidence = sha256() if audit else None
    terms = []
    for start in range(0, TARGETS, 64):
        take = (indices >= start) & (indices < start + 64)
        raw = net.logits(hidden[take])
        require(
            raw.dtype == torch.float32 and raw.shape == (64, net.cfg.text_vocab),
            "bad tile",
        )
        terms.append(F.cross_entropy(raw, labels[take], reduction="none"))
        if audit and start <= _EDIT:
            # Include the first altered token's complete prediction, never its loss.
            evidence.update(memoryview(raw[: _EDIT + 1 - start].contiguous().numpy()))
        del raw
    loss = torch.cat(terms)
    require(
        loss.dtype == torch.float32
        and torch.isfinite(loss).all()
        and (loss >= 0).all(),
        "invalid vocabulary scores",
    )
    return loss.numpy(), evidence.digest() if audit else None


def _mutation(net, view, prefix, offset, routes, loss, evidence):
    changed = view.clone()
    suffix = changed[:, -TARGETS + _EDIT :]
    suffix.copy_((suffix + 1) % net.cfg.text_vocab)
    other = _routes(net, changed, prefix, offset)
    stop = _EDIT // 32 + 1
    require(
        all(
            torch.equal(a[:, :stop], b[:, :stop])
            for a, b in zip(routes, other, strict=True)
        ),
        "future labels affected addresses",
    )
    shifted, proof = _off(net, changed, prefix, offset, other, audit=True)
    require(
        proof == evidence and np.array_equal(loss[:_EDIT], shifted[:_EDIT]),
        "prediction changed before observing the edited token",
    )


def _direct(net, view, offset, old, routes, loss, evidence):
    direct = net.commit(view[:, :-TARGETS])
    projected = _patch(direct, _rebuild(direct, offset - GUARD, old))
    other = _routes(net, view, projected, offset)
    require(
        all(torch.equal(a, b) for a, b in zip(routes, other, strict=True)), "page drift"
    )
    trial, proof = _off(net, view, projected, offset, other, audit=True)
    require(
        np.array_equal(loss, trial) and evidence == proof,
        "direct factorized prefill drift",
    )


def _collect(net, ids, prior, ordered, tail, audit):
    offset = ids.size(1) - tail
    cut = offset - GUARD
    records = np.empty((2, 2, TARGETS), dtype=np.float32)
    pages = [[None, None, None] for _ in range(2)]
    controls = [None, None]
    checks = []
    for source in (0, 1):
        common = net.commit(ids[source : source + 1, :cut])
        delta, _ = factor(common.full, cut)
        for dest in (source, 1 - source):
            swap = source ^ dest
            view = torch.cat(
                (ids[source : source + 1, :cut], ids[dest : dest + 1, cut:]), 1
            )
            past = net.commit(view[:, cut:-TARGETS], state=common)
            routes = _routes(net, view, past, offset)
            global_ids, local = routes
            if pages[dest][0] is not None:
                require(torch.equal(pages[dest][0], local[0]), "different recent pages")
            pages[dest][0] = local[0]
            pages[dest][1 + swap] = global_ids[0]

            intact, _ = _off(net, view, past, offset, routes)
            anchor = 16 if swap else 9
            require(
                np.array_equal(intact, prior[dest, anchor]), "changed forced baseline"
            )
            projected = _patch(past, delta)
            loss, proof = _off(net, view, projected, offset, routes, audit=audit)
            records[dest, swap] = loss
            observe = ObserveZero(net)
            blank = read(observe, view, projected, local, True)
            require(
                np.array_equal(blank.numpy(), prior[dest, anchor + 1]),
                "linear removal drift",
            )
            if controls[dest] is not None:
                require(
                    not differences(controls[dest], observe.packet).any(),
                    "zero packet drift",
                )
            else:
                controls[dest] = tuple(t.clone() for t in observe.packet)
            del observe
            if audit:
                _mutation(net, view, projected, offset, routes, loss, proof)
            del projected, past
            if audit:
                _direct(net, view, offset, common.full, routes, loss, proof)
                checks.append(dict(direct=True, mutation=True, zero=True, mass=True))
        del common
    require(
        digest([torch.stack(row).tolist() for row in pages]) == ordered,
        "address receipt drift",
    )
    return records, checks


@torch.inference_mode()
def _measure(net, ids, prior, ordered, *, tail, audit):
    spec = {SHORT: ("200m", LENGTH), 4096: ("tiny", 12288)}
    require(type(tail) is int and tail in spec, "unsupported geometry")
    size, width = spec[tail]
    require(
        type(net) is model.previous.Model
        and type(net.refiner) is model.ResidualReader
        and net.cfg == model.preset("F2", size)
        and not net.training
        and len(net.encoder) == 1
        and net.encoder[0].window == 256
        and all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in net.parameters()
        )
        and torch.get_num_threads() == 1
        and type(audit) is bool,
        "expected one-thread frozen CPU F2",
    )
    require(
        type(ids) is torch.Tensor
        and ids.device.type == "cpu"
        and ids.dtype == torch.long
        and ids.layout == torch.strided
        and ids.shape == (2, width)
        and ((ids >= 0) & (ids < net.cfg.text_vocab)).all()
        and type(prior) is np.ndarray
        and prior.shape == (2, 18, TARGETS)
        and prior.dtype == np.float32
        and np.isfinite(prior).all()
        and prior.min() >= 0
        and np.array_equal(prior[:, 10], prior[:, 17])
        and type(ordered) is str
        and len(ordered) == 64
        and all(c in "0123456789abcdef" for c in ordered),
        "expected aligned pair and matched native receipt",
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        return _collect(net, ids, prior, ordered, tail, audit)


def measure(net, ids, prior, ordered, *, audit=False):
    """Return FP32 [recipient, exchange, target] pointer-off NLL and four or zero audit dicts.

    The caller authenticates the endpoint, pair order and native archive. prior and
    ordered are the scores and address hash from source_131.run.decode. Set audit
    for both first-language pairs. No result from this call may replace native data.
    """
    return _measure(net, ids, prior, ordered, tail=SHORT, audit=audit)
