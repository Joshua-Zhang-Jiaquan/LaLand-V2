"""Intervene on the frozen L historical read only, after the clean H prefix plan."""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from data import check
from evaluate import probe
from model import page_read, state_of, valid_tokens

MODES = (
    "learned",
    "oracle",
    "wrong",
    "recent3",
    "recent1",
    "shuffle",
    "linear_only",
    "sparse_only",
)
CONDITIONS = ("intact", "removed", "updated", "unrelated")


def page_sets(selected, count, requested, seed):
    """Use a shared companion page to isolate one oracle/wrong substitution."""
    check(0 <= requested < count - 3, "evidence is invalid or in the last three pages")
    check(len(selected) == len(set(selected)) == 2, "invalid selected pair")
    check(all(0 <= j < count - 1 for j in selected), "out-of-prefix selection")
    recent = count - 1
    common = next(j for j in selected if j != requested)
    rng = np.random.default_rng(seed)
    options = [j for j in range(count - 1) if j not in {requested, *selected}]
    check(bool(options), "short history")
    wrong = int(rng.choice(options))
    original = [recent, *selected]
    return {
        "learned": original,
        "oracle": [recent, requested, common],
        "wrong": [recent, wrong, common],
        "recent3": [recent, recent - 1, recent - 2],
        "recent1": [recent],
        "shuffle": original,
        "linear_only": [],
        "sparse_only": original,
    }


def read_bank(state, ids, mode):
    """The carried prior is already exclusive of the most recent historical page."""
    _, _, prior, full, keys, values, _ = state
    count = keys.shape[1]
    check(mode in MODES and len(set(ids)) == len(ids) <= 3, "invalid historical intervention")
    check(all(0 <= j < count for j in ids), "invalid page")
    check(bool(ids) == (mode != "linear_only"), "inconsistent history")
    check(not ids or ids[0] == count - 1, "recent page must occupy slot zero")
    # Preserve the three-page attention layout across all interventions.
    pages = torch.tensor(ids + [-1] * (3 - len(ids)), device=keys.device).view(1, 1, 3)
    mask = valid_tokens(pages, 16)
    k, v = page_read(keys, pages), page_read(values, pages)
    if mode == "sparse_only":
        history = torch.zeros_like(prior)
        size = 0
    elif mode == "linear_only":
        history = full
        size = count * 16
    else:
        size = (count - len(ids)) * 16
        dropped = state_of(k[:, :, :, 16:], v[:, :, :, 16:], mask[:, :, 16:])
        history = prior - dropped if size else torch.zeros_like(prior)
    if mode == "shuffle":
        # Perturb the value alignment on the distant pages only. Subtraction above
        # uses the true original writes and the recent read remains unchanged.
        v = torch.cat((v[:, :, :, :16], v[:, :, :, 16:].roll(1, dims=3)), dim=3)
    return history, k, v, mask, pages.new_full((1, 1), size)


def prepared(m, state):
    count = state[4].shape[1]
    check(count >= 8 and count * 16 + 32 <= m.cfg.max_seq and count % 2 == 0, "bad prefix length")
    y = torch.full((1, 1, 32), m.cfg.mask_id, dtype=torch.long, device=state[4].device)
    rot = m.rotation(y, count * 16)
    diag = {}
    plan, bank, chosen, aux, _ = m.prepare(y, rot, False, True, state, diagnostics=diag)
    return (
        rot,
        plan,
        bank,
        chosen[0, 0].tolist(),
        aux[1][0, 0].tolist(),
        diag["regions"][0, 0].tolist(),
    )


def decode(m, rot, plan, bank, seed, target):
    """Greedy four-pass pilot generation and parallel masked NLL at the first pass."""
    y = torch.full((1, 1, 32), m.cfg.mask_id, dtype=torch.long, device=plan.device)
    rng = torch.Generator(device=y.device).manual_seed(seed)
    valid = torch.ones((), device=y.device, dtype=torch.bool)
    for t in range(4, 0, -1):
        h, _, mass = m.denoise(y, y.new_full((1, 1), t), rot, plan, bank)
        valid.logical_and_(torch.isfinite(mass))
        if t == 4:
            logits = m.logits(h[0, 0, :4])
            valid.logical_and_(torch.isfinite(logits).all())
            losses = F.cross_entropy(logits, target, reduction="none")
            first = logits[0].argmax()
        reveal = (y == m.cfg.mask_id) & (
            torch.rand(y.shape, device=y.device, generator=rng) < 1 / t
        )
        z = m.logits(h[reveal])
        if len(z):
            valid.logical_and_(torch.isfinite(z).all())
            y[reveal] = z.argmax(-1)
    check(bool(valid) and torch.isfinite(losses).all().item(), "nonfinite generation")
    correct = y[0, 0, :4] == target
    return dict(
        predicted=y[0, 0, :4].tolist(),
        nll=float(losses.mean()),
        first_nll=float(losses[0]),
        first=int(first == target[0]),
        exact=int(correct.all()),
        matches=int(correct.sum()),
        background=float(mass),
    )


@torch.no_grad()
def trial(m, doc, domain, j, rep, n=16384):
    """One matched four-condition trial. Keep the historical pilot repeat unchanged."""
    d = ("english", "chinese").index(domain)
    binding_seed = 4200 + d * 100 + j + 10000 * rep
    reveal_seed = 9000 + d * 20 + j + 10000 * rep
    inputs, targets, pos = probe(doc, n, j, binding_seed)
    count = (n - 32) // 16
    device = m.bos.device
    cases = {}
    for i, name in enumerate(CONDITIONS):
        requested = (pos // 16, pos // 16, count - 8, count - 16)[i]
        x = inputs[i]
        if name != "removed":
            check(np.array_equal(x[-8:], x[requested * 16 : requested * 16 + 8]), "wrong key")
            check(
                np.array_equal(targets[i], x[requested * 16 + 8 : requested * 16 + 12]),
                "wrong answer",
            )
        else:
            check(np.array_equal(x[pos : pos + 12], doc[pos : pos + 12]), "evidence persists")
        state = m.commit(torch.as_tensor(x[None].astype("int64"), device=device))
        target = torch.as_tensor(targets[i].astype("int64"), device=device)
        rot, plan, original, pair, shortlist, regions = prepared(m, state)
        results = {}
        pages = page_sets(pair, count, requested, reveal_seed + 50000)
        for mode, ids in pages.items():
            bank = original if mode == "learned" else read_bank(state, ids, mode)
            # Same noise and prefix within a case. No answer goes into the prediction.
            result = decode(m, rot, plan, bank, reveal_seed, target)
            results[mode] = dict(result, pages=ids)
        cases[name] = dict(
            prompt_sha256=hashlib.sha256(x).hexdigest(),
            target=target.tolist(),
            requested_page=requested,
            region_ids=regions,
            shortlist=shortlist,
            selected=pair,
            region_hit=int(requested // 8 in regions),
            candidate_hit=int(requested in shortlist),
            hit=int(requested in pair),
            results=results,
        )
    return dict(
        domain=domain,
        id=j,
        repeat=rep,
        binding_seed=binding_seed,
        reveal_seed=reveal_seed,
        span=n,
        prefix=n - 32,
        gap=n - 40 - (pos + 12),
        cases=cases,
    )
