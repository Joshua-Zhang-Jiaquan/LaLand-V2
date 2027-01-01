"""Cross the old-write multiplier with the decoder's nonexact token count."""

import numpy as np
import torch

import model as block
from aged_linear import observation as aged
from donor_65.members import require
from dual_greedy.f2 import F2
from remote_cues.intervention import losses
from source_131 import GUARD, LENGTH, SHORT, TARGETS
from source_131.observation import history
from window_gain import digest


def _references(carry, local, boundary):
    """Rebuild both backgrounds from one pass over the full view's clean K/V pages.

    Accumulate FP32 page writes in FP64, separately on each side of the
    boundary. Compare boundary and prefix (prior, full) plus all eight reads.
    The latter stop before the most recent page and omit both selected pages.
    """
    edge = boundary // 16
    start = carry.keys.size(1) - TARGETS // 16
    points = [edge - 1, edge, start - 1, start] + [start + 2 * j - 1 for j in range(8)]
    sums = {}
    cursor = 0
    for stop in sorted(set(points)):
        if cursor in (0, edge):
            total = magnitude = 0.0
        while cursor < stop:
            end = min(stop, cursor + 32)
            tile = torch.arange(cursor, end)[None, None]
            k, v = (a.fetch(tile)[:, 0] for a in (carry.keys, carry.values))
            writes = block.state_of(k, v).double()
            total = total + writes.sum(1, keepdim=True)
            magnitude = magnitude + writes.abs().sum(1, keepdim=True)
            cursor = end
        sums[stop] = (total, magnitude)
    selected = block.state_of(carry.keys.fetch(local), carry.values.fetch(local)).double().sum(2)
    refs = {}
    for factor in (1.0, 0.5):
        def joined(i):
            return torch.cat([
                factor * sums[p][i] if p <= edge else factor * sums[edge][i] + sums[p][i]
                for p in points
            ], 1)

        expected = joined(0)
        expected[:, 4:] -= selected
        refs[factor] = (expected, joined(1).clamp_min(1.0))
    return refs


def _observe(net, view, initial, boundary, audit):
    scores = np.empty((4, 2, 8, 32), dtype=np.float32)
    tests = {}
    counts, masses = [], []
    start = view.size(1) - TARGETS
    half = boundary // 2
    # Each decoded pair shares one packet, including the plan and pointer.
    for factor, cells in ((1.0, ((0, 0), (2, half))), (0.5, ((1, half), (3, 0)))):
        state = aged._scale(initial, boundary, factor)
        prefix = net.commit(view[:, boundary:-TARGETS], state=state)
        require(prefix.keys.size(1) * 16 == start, "unexpected pre-target position")
        weight = start if factor == 1 else start - half
        aged._mass(prefix.prior, torch.tensor([[weight - 16]]))
        aged._mass(prefix.full, torch.tensor([[weight]]))
        if factor == 1:
            routes = aged._routes(net, view, prefix, boundary)
        packet, carry = aged._prepare(net, view, prefix, boundary, routes)
        labels, _, _, bank = packet
        masses.append(aged._mass(bank[0], bank[4] - (start - weight)))
        if audit:
            if factor == 1:
                refs = _references(carry, routes[1], boundary)
            ref, scale = refs[factor]
            actual = torch.cat((state.prior, state.full, prefix.prior, prefix.full, bank[0]), 1)
            delta = (actual.double() - ref).abs()
            scaled = float((delta / scale).max())
            require(scaled <= 64 * torch.finfo(torch.float32).eps, "explicit split mismatch")
            tests["split_max_scaled"] = max(tests.get("split_max_scaled", 0.0), scaled)
            tests["split_max_abs"] = max(tests.get("split_max_abs", 0.0), float(delta.max()))
        del carry
        for policy, debt in cells:
            hidden, adjusted = aged._decode(net, packet, debt)
            require(torch.equal(adjusted[4], bank[4] - debt), "decoder count mismatch")
            counts.append(adjusted[4])
            raw = losses(
                net, hidden, adjusted, labels, torch.ones_like(labels[:, :, 0], dtype=torch.bool)
            )
            require(raw.dtype == torch.float32 and raw.shape == (8, 32, 2), "wrong losses")
            scores[policy] = raw.permute(2, 0, 1).numpy()
            if audit and policy == 2:
                aged._mutate(net, view, prefix, boundary, routes, debt, (hidden, adjusted))
        del packet, prefix, bank
    if audit:
        tests.update(
            background_min=int(torch.stack(counts).min()),
            background_max=int(torch.stack(counts).max()),
            mass_min=float(torch.stack(masses).min()),
            mass_max=float(torch.stack(masses).max()),
            mutations_checked=1,
            verified_primary=True,
            verified_pages=True,
        )
    return scores, routes, tests


@torch.inference_mode()
def measure(net, ids, prior, ordered, *, tail=SHORT, audit=False):
    """Return (scores, audits) for a caller-authenticated F2 pair and source_131 archive.

    scores is FP32 [2 recipients, 2 intact/exchanged, 4 policies, 2 pointer
    live/off, 8 blocks, 32 slots]. In (state, count) order the policies are
    Full/Full, Half/Half, Full/Half, Half/Full. Half state halves pre-boundary
    writes. Half count subtracts half the boundary length (32,768 at 131K)
    only when decoding. prior is the original FP32 [2,18,8,32] loss array
    and ordered its ordered page digest. audits is empty or four records in
    source then intact/exchanged order, each testing the new Full/Half cell.
    """
    F2(net)
    require(
        type(audit) is bool
        and type(tail) is int
        and len(net.encoder) == 1
        and net.encoder[0].window == GUARD
        and net.cfg.memory == "additive"
        and isinstance(ids, torch.Tensor)
        and ids.device.type == "cpu"
        and ids.dtype == torch.long
        and ids.ndim == 2
        and ids.size(0) == 2
        and (ids.size(1), tail) in ((LENGTH, SHORT), (12288, 4096))
        and ids.size(1) <= net.cfg.max_seq
        and ((0 <= ids) & (ids < net.cfg.text_vocab)).all()
        and isinstance(prior, np.ndarray)
        and prior.shape == (2, 18, 8, 32)
        and prior.dtype == np.float32
        and np.isfinite(prior).all()
        and prior.min() >= 0
        and type(ordered) is str,
        "expected an authenticated reciprocal F2 pair",
    )
    boundary = ids.size(1) - tail
    cut = boundary - 4096
    scores = np.empty((2, 2, 4, 2, 8, 32), dtype=np.float32)
    routes = [[None] * 3 for _ in range(2)]
    audits = []
    for source in range(2):
        common = net.commit(ids[source : source + 1, :cut])
        for dest in (source, 1 - source):
            swap = source ^ dest
            view = history(ids, source, dest, tail)
            initial = net.commit(view[:, cut:boundary], state=common)
            raw, (full, local), tests = _observe(net, view, initial, boundary, audit)
            del initial
            old = 15 if swap else 8
            require(
                raw[0].tobytes() == prior[dest, old : old + 2].tobytes(),
                "native likelihood changed",
            )
            if routes[dest][0] is not None:
                require(torch.equal(routes[dest][0], local[0]), "exchanged recent pair changed")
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
