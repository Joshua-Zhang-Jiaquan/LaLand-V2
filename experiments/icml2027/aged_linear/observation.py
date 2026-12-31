"""Frozen F2 readouts with one fixed age boundary. Keep the complete writer archive."""

import math

import numpy as np
import torch

import model as block
from architecture import archive, lexical
from copy_state.dense import addresses
from donor_65.members import require
from dual_greedy.f2 import F2
from remote_cues.intervention import losses
from scope_pages import pairs
from source_131 import LENGTH, SHORT, TARGETS, GUARD
from source_131.observation import history
from window_gain import digest


def _mass(state, count):
    """phi contributes sqrt(2d) units of total feature mass per weighted token."""
    mass = state[..., -1]
    expected = count[..., None].double() * math.sqrt(mass.size(-1))
    require(
        state.dtype == torch.float32
        and torch.isfinite(state).all()
        and (mass > 0).all()
        and torch.allclose(mass.double().sum(-1), expected, rtol=1e-5, atol=1e-5),
        "incorrect weighted linear mass",
    )
    return mass


def _scale(state, boundary, factor):
    require(
        factor in (1.0, 0.5, 0.0)
        and state.keys.size(1) * 16 == boundary
        and state.history is None
        and state.delay is None,
        "unexpected accumulator boundary",
    )
    aged = (
        state
        if factor == 1
        else state._replace(prior=state.prior * factor, full=state.full * factor)
    )
    for value, n in ((aged.prior, boundary - 16), (aged.full, boundary)):
        if factor:
            _mass(value, torch.tensor([[factor * n]]))
        else:
            require(not value.count_nonzero(), "incomplete reset")
    return aged


def _routes(net, view, prefix, boundary):
    # Same immutable lexical lookup as prepare, without scoring a global predictor.
    pos = torch.arange(view.size(1) - TARGETS, view.size(1), 32) // 16
    new = view[:, -TARGETS:].reshape(1, -1, 16).int()
    ranked, _ = lexical.lookup(
        new,
        pos,
        prefix.keys.size(1),
        prefix.index,
        archive.Pages.append(prefix.copy_ids, new),
        1,
        text_vocab=net.cfg.text_vocab,
    )
    global_ids, local = pairs(ranked, pos, start=boundary // 16)
    require((local * 16 >= boundary).all(), "decayed page in exact set")
    return global_ids, local


def _prepare(net, view, prefix, boundary, routes):
    labels = view[:, -TARGETS:].reshape(1, 8, 32)
    start = view.size(1) - TARGETS
    rot = net.rotation(labels, start)
    global_ids, local = routes
    diag = {"force": local}
    plan, bank, chosen, _, carry = net.prepare(labels, rot, False, False, prefix, diagnostics=diag)
    pos = torch.arange(start, view.size(1), 32) // 16
    g, r = pairs(diag["candidates"], pos, start=boundary // 16)
    require(
        torch.equal(g, global_ids) and torch.equal(r, local) and torch.equal(chosen, local),
        "ordered lexical addresses changed",
    )
    addresses(view, chosen, bank[5])
    exact = torch.cat(((pos - 1)[None, :, None], chosen), -1)
    require(
        (exact * 16 >= boundary).all()
        and bank[3].all()
        and torch.equal(bank[1], carry.keys.token_read(exact))
        and torch.equal(bank[2], carry.values.token_read(exact))
        and torch.equal(bank[5].recent, view.reshape(-1, 16)[pos - 1][None])
        and torch.equal(bank[4], (pos[None] - 3) * 16),
        "incorrect exact pages or unweighted count",
    )
    return (labels, rot, plan, bank), carry


def _decode(net, packet, discount):
    labels, rot, plan, bank = packet
    # The two refiner reads use only count > 0. The decoder uses its value.
    count = bank[4] - discount
    require((count > 0).all(), "empty background")
    adjusted = (*bank[:4], count, bank[5])
    hidden, _, mass = net.denoise(labels, labels.new_ones(labels.shape[:2]), rot, plan, adjusted)
    require(torch.isfinite(hidden).all() and torch.isfinite(mass).all(), "nonfinite decoder")
    return hidden, adjusted


def _split(aged, prefix, carry, bank, local, boundary):
    """Chronological FP64 sums of independently recomputed FP32 page writes.

    Apply 1/2 per old write before accumulation. Inspect both boundary and
    pre-target states, plus all eight backgrounds after exact-page exclusion.
    """
    start = prefix.keys.size(1)
    edge = boundary // 16
    probes = {edge - 1: aged.prior, edge: aged.full, start - 1: prefix.prior, start: prefix.full}
    reads = [start + 2 * j - 1 for j in range(8)]  # exclude the latest page
    needed = sorted(set(probes).union(reads))
    snapshots = {}
    total = torch.zeros_like(aged.full, dtype=torch.float64)
    magnitude = torch.zeros_like(total)
    offset = 0
    for keys, values in zip(carry.keys.chunks, carry.values.chunks, strict=True):
        for k, v in zip(keys.split(32, 1), values.split(32, 1), strict=True):
            writes = block.state_of(k, v).double()
            writes[:, : max(0, edge - offset)] *= 0.5
            stop = offset + k.size(1)
            for p in needed:
                if offset < p <= stop:
                    a = writes[:, : p - offset]
                    snapshots[p] = (
                        total + a.sum(1, keepdim=True),
                        magnitude + a.abs().sum(1, keepdim=True),
                    )
            total += writes.sum(1, keepdim=True)
            magnitude += writes.abs().sum(1, keepdim=True)
            offset = stop
            if offset >= needed[-1]:
                break
        if offset >= needed[-1]:
            break
    require(len(snapshots) == len(needed), "incomplete explicit split")
    # Subtract two unit-weight pages individually, independently of the
    # native single 32-token contraction.
    selected = block.state_of(carry.keys.fetch(local), carry.values.fetch(local)).double().sum(2)
    checks = [(x, *snapshots[p]) for p, x in probes.items()]
    for j, p in enumerate(reads):
        ref, abs_sum = snapshots[p]
        checks.append((bank[0][:, j : j + 1], ref - selected[:, j : j + 1], abs_sum))
    delta = torch.cat([(x.double() - ref).abs() for x, ref, _ in checks], 1)
    scale = torch.cat([m for _, _, m in checks], 1).clamp_min(1.0)
    scaled = float((delta / scale).max())
    require(scaled <= 64 * torch.finfo(torch.float32).eps, "explicit chronological split mismatch")
    return dict(split_max_abs=float(delta.max()), split_max_scaled=scaled)


def _mutate(net, view, prefix, boundary, routes, discount, original):
    # Change the label itself and every subsequent ID after eleven visible
    # slots of the final block. Even the query for this block must be unchanged.
    altered = view.clone()
    altered[:, -21:] = (altered[:, -21:] + 1) % net.cfg.text_vocab
    require((altered[:, -21:] != view[:, -21:]).all(), "ineffective suffix mutation")
    packet, _ = _prepare(net, altered, prefix, boundary, routes)
    other = _decode(net, packet, discount)

    def prediction(result):
        hidden, bank = result
        row = (0, 7, slice(11, 12))
        raw = net.logits(hidden[row])
        combined = net.copy_head.combine(raw, hidden, bank[5], row)
        return hidden.flatten(1, 2)[:, :236], raw, combined

    require(
        all(
            torch.equal(a, b) for a, b in zip(prediction(original), prediction(other), strict=True)
        ),
        "prediction changed with unseen labels",
    )


def _observe(net, view, initial, boundary, audit):
    scores = np.empty((4, 2, 8, 32), dtype=np.float32)
    counts = []
    masses = []
    tests = {}
    for policy, factor in enumerate((1.0, 0.5, 0.0)):
        aged = _scale(initial, boundary, factor)
        prefix = net.commit(view[:, boundary:-TARGETS], state=aged)
        if policy == 0:
            routes = _routes(net, view, prefix, boundary)
        discount = int((1 - factor) * boundary)
        target_start = view.size(1) - TARGETS
        require(prefix.keys.size(1) * 16 == target_start, "unexpected pre-target position")
        _mass(prefix.prior, torch.tensor([[target_start - discount - 16]]))
        _mass(prefix.full, torch.tensor([[target_start - discount]]))
        packet, carry = _prepare(net, view, prefix, boundary, routes)
        labels, _, _, bank = packet
        mass = _mass(bank[0], bank[4] - discount)
        if audit and policy == 1:
            tests.update(_split(aged, prefix, carry, bank, routes[1], boundary))
        del carry
        # Reuse the exact same Half read, changing only the decoder count.
        policies = ((1, discount), (3, 0)) if policy == 1 else ((policy, discount),)
        for out, debt in policies:
            hidden, adjusted = _decode(net, packet, debt)
            raw = losses(
                net, hidden, adjusted, labels, torch.ones_like(labels[:, :, 0], dtype=torch.bool)
            )
            require(raw.dtype == torch.float32, "expected native FP32 losses")
            scores[out] = raw.permute(2, 0, 1).numpy()
            counts.append(adjusted[4])
            masses.append(mass)
            if audit and out == 1:
                _mutate(net, view, prefix, boundary, routes, debt, (hidden, adjusted))
            if out == 2:
                # These determine every raw logit and aligned pointer term.
                reset = tuple(x.clone() for x in (hidden, *adjusted[5]))
        del prefix, packet, bank
    if audit:
        tests.update(
            background_min=int(torch.stack(counts).min()),
            background_max=int(torch.stack(counts).max()),
            mass_min=float(torch.stack(masses).min()),
            mass_max=float(torch.stack(masses).max()),
            mutations_checked=1,
            verified_pages=True,
            verified_primary=True,
            reset_invariant=True,
        )
    return scores, routes, reset, tests


@torch.inference_mode()
def measure(net, ids, prior, ordered, *, tail=SHORT, audit=False):
    """Return paired losses [recipient, exchange, policy, pointer, block, slot].

    Policies are Full, Half, Reset, Count control. Pointer modes are live
    then disabled. The caller authenticates the checkpoint and prior archive.
    """
    F2(net)
    require(
        type(audit) is bool
        and type(tail) is int
        and len(net.encoder) == 1
        and net.encoder[0].window == GUARD
        and net.cfg.memory == "additive"
        and ids.device.type == "cpu"
        and ids.dtype == torch.long
        and ids.ndim == 2
        and ids.size(0) == 2
        and (ids.size(1), tail) in ((LENGTH, SHORT), (12288, 4096))
        and ids.size(1) <= net.cfg.max_seq
        and ((0 <= ids) & (ids < net.cfg.text_vocab)).all()
        and prior.shape == (2, 18, 8, 32)
        and prior.dtype == np.float32
        and np.isfinite(prior).all()
        and prior.min() >= 0,
        "expected an authenticated reciprocal F2 pair",
    )
    boundary = ids.size(1) - tail
    cut = boundary - 4096
    scores = np.empty((2, 2, 4, 2, 8, 32), dtype=np.float32)
    routes = [[None, None, None] for _ in range(2)]
    resets = [None, None]
    audits = []
    for source in range(2):
        common = net.commit(ids[source : source + 1, :cut])
        for dest in (source, 1 - source):
            swap = source ^ dest
            view = history(ids, source, dest, tail)
            initial = net.commit(view[:, cut:boundary], state=common)
            raw, (full, local), reset, tests = _observe(net, view, initial, boundary, audit)
            del initial
            old = 15 if swap else 8
            require(np.array_equal(raw[0], prior[dest, old : old + 2]), "native likelihood changed")
            if resets[dest] is not None:
                require(torch.equal(routes[dest][0], local[0]), "exchanged recent pair changed")
                require(
                    all(torch.equal(a, b) for a, b in zip(resets[dest], reset, strict=True))
                    and np.array_equal(scores[dest, 1 - swap, 2], raw[2]),
                    "reset prediction changed",
                )
            resets[dest] = reset
            scores[dest, swap] = raw
            routes[dest][0] = local[0]
            routes[dest][1 + swap] = full[0]
            if audit:
                audits.append(tests)
        del common
    require(
        digest([torch.stack(row).tolist() for row in routes]) == ordered,
        "changed global or translated recent pages",
    )
    return scores, audits
