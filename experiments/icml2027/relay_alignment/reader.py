"""Modify the alignment input only. No changes to the archive, linear state or writer."""

import torch

from confirmation_training.binding import bind
from cycle_three.model import Address
from data import check
from evaluation import linked
from one_index.development import equivalent
from . import MODES
from .cue import relay


def propose(bank):
    check(len(bank) == 6 and isinstance(bank[5], Address), "missing aligned pointer")
    r = bank[5]
    return relay(r.recent, r.ids.unflatten(-1, (2, 16)), r.valid.unflatten(-1, (2, 16)))


def substitute(prepared, cue):
    rot, plan, bank = prepared
    address = bank[5]
    check(
        isinstance(address, Address)
        and cue.dtype == address.recent.dtype
        and cue.device == address.recent.device
        and cue.shape == address.recent.shape,
        "invalid alignment cue",
    )
    return rot, plan, (*bank[:5], address._replace(recent=cue))


def reverse(cue):
    """Reverse just the nonnegative suffix without moving its padding."""
    live = cue >= 0
    check(not (live[..., :-1] & ~live[..., 1:]).any(), "non-prefix padding")
    rank = live.long().cumsum(-1)
    return torch.where(
        live, cue.gather(-1, (cue.size(-1) - rank).clamp_max(cue.size(-1) - 1)), cue
    )


@torch.inference_mode()
def verify_hidden(m, original, altered, prefix):
    """Exact control at a shared (including previously generated) partial answer."""
    y = torch.full((1, 1, 32), m.cfg.mask_id, device=m.bos.device, dtype=torch.long)
    y[0, 0, : len(prefix)] = prefix
    first, second = (
        m.denoise(y, y.new_ones((1, 1)), *prepared)[0]
        for prepared in (original, altered)
    )
    d = m.cfg.d_model
    check(
        first.size(-1) == d + 32 and torch.equal(first[..., :d], second[..., :d]),
        "cue changed the decoder",
    )
    choice = (slice(None), 0, len(prefix))
    scores = [
        m.score_slots(h, bundle[2], choice, copy=False)
        for h, bundle in ((first, original), (second, altered))
    ]
    check(
        torch.equal(*scores) and torch.isfinite(scores[0]).all(),
        "cue changed the non-copy distribution",
    )


@torch.inference_mode()
def prepare(m, variant, past, seed, pair, expected_cue):
    """Neither the answer, score, role nor annotation enters the proposed read."""
    chosen, route = linked._read(variant, past, seed, "learned")
    check(route["pages"] == pair, "unexpected adaptive pair")
    normal, _ = linked._read(m, past, seed, "forced", pair)
    equivalent(chosen, normal)
    eligible, cue = propose(normal[2])
    check(
        eligible.item() and cue[0, 0].tolist() == expected_cue,
        "mismatched intermediate",
    )
    other, details = linked._read(m, past, seed, "forced", pair[::-1])
    check(
        details["pages"] == pair[::-1]
        and torch.equal(normal[2][5].recent, other[2][5].recent)
        and torch.equal(normal[2][5].ids.roll(16, -1), other[2][5].ids),
        "failed swap",
    )
    return dict(
        actual=normal,
        intermediate=substitute(normal, cue),
        swapped=other,
        both=substitute(other, cue),
        reversed=substitute(normal, reverse(cue)),
    )


@torch.inference_mode()
def score(m, bundles, seed, target, old, source):
    check(
        tuple(bundles) == MODES and len(target) in (3, 4), "different score conditions"
    )
    predictions = {
        name: linked._predict(m, bundle, seed) for name, bundle in bundles.items()
    }
    for name, control in (
        ("intermediate", "actual"),
        ("both", "swapped"),
        ("reversed", "actual"),
    ):
        verify_hidden(m, bundles[control], bundles[name], predictions[control][0][:2])
    values = {}
    for k, prepared in bundles.items():
        # Reuse the exact previously generated prefix, including its first
        # score. The target enters only after all five completions.
        cached = predictions[k]
        fn = bind(linked._score, _predict=lambda *a, **kw: cached)
        values[k] = fn(m, prepared, seed, target, old)
    check(
        all(v == source[k] for k, v in values["actual"].items()),
        "original CPU score not reproduced",
    )
    return values
