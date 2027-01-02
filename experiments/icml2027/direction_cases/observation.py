"""Historical F2, one training window. No checkpoint, token or logit export."""

from hashlib import sha256
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

import model as block
from aged_linear.observation import _mass, _scale
from copy_state.dense import addresses
from donor_65.members import require
from opening_direction import terms

from . import CUT, EDGE, FULL, PREFIX, TARGETS, expected

TEXT = 248070


def _digest(h, value):
    # Hash in native layout order after a bounded contiguous copy.
    x = value.contiguous().view(torch.uint8).numpy()
    h.update(str((tuple(value.shape), str(value.dtype))).encode())
    h.update(memoryview(x))


def _proof(*values):
    h = sha256()
    for v in values:
        _digest(h, v)
    return h.hexdigest()


def _writes(past, drop):
    """Reconstruct the historical scan with its exact 4,096-token cuts."""
    require(
        drop in (0, EDGE)
        and past.history is past.delay is past.latent is None
        and past.keys.start == past.values.start == 0
        and past.keys.size(1) == past.values.size(1) == PREFIX // 16,
        "wrong prefix or writer",
    )
    init = torch.zeros_like(past.full)
    h = sha256()
    start = 0
    for a, b in zip(past.keys.chunks, past.values.chunks, strict=True):
        for k, v in zip(a.split(256, 1), b.split(256, 1), strict=True):
            n = k.size(1) * 16
            require(
                k.size(1) == v.size(1)
                and start % EDGE == 0
                and n == min(EDGE, PREFIX - start),
                "writer tile drift",
            )
            if start:
                _digest(h, k)
                _digest(h, v)
            per = block.state_of(k, v)
            acc = torch.cat((init, per), 1).cumsum(1)
            init = acc[:, -1:].clone()
            if not start and drop:
                init.zero_()
            start += n
    require(
        start == PREFIX
        and torch.equal(init, past.full)
        and torch.equal(acc[:, -2:-1], past.prior),
        "additive reconstruction drift",
    )
    for item, count in ((past.full, PREFIX - drop), (past.prior, PREFIX - drop - 16)):
        _mass(item, torch.tensor([[count]]))
    return h.hexdigest()


def _decode(net, view, past, fixed, drop, disabled, work):
    labels = view[:, -TARGETS:].reshape(1, 8, 32)
    pos = torch.arange(PREFIX, FULL, 32) // 16
    decisions = {"force": fixed, "no_linear": disabled}
    rot = net.rotation(labels, PREFIX)
    plan, bank, chosen, _, carry = net.prepare(
        labels, rot, False, False, past, diagnostics=decisions
    )
    exact = torch.cat(((pos - 1)[None, :, None], chosen), -1)
    require(
        torch.equal(chosen, fixed)
        and (exact * 16 >= EDGE).all()
        and (chosen < (pos - 1)[None, :, None]).all()
        and (chosen[..., 0] != chosen[..., 1]).all()
        and bank[3].all()
        and torch.equal(bank[1], carry.keys.token_read(exact))
        and torch.equal(bank[2], carry.values.token_read(exact)),
        "nonlocal, changed or invalid ordered pages",
    )
    addresses(view, chosen, bank[5])
    if disabled:
        require(
            not bank[0].count_nonzero() and not bank[4].count_nonzero(),
            "global path was still active",
        )
    else:
        require(torch.equal(bank[4], (pos[None] - 3) * 16), "wrong pre-discount count")
        # Both refiner reads use positivity. Adjust the magnitude before the decoder.
        count = bank[4] - drop
        require((count > 0).all(), "empty adjusted state")
        _mass(bank[0], count)
        bank = (*bank[:4], count, bank[5])
    hidden, _, mass = net.denoise(labels, labels.new_ones((1, 8)), rot, plan, bank)
    require(
        torch.isfinite(mass).all() and torch.isfinite(hidden).all(), "invalid decoder"
    )
    work["decodes"] += 1
    # The AR decoder takes plan and bank[:5]. The separate pointer is never scored.
    return (
        hidden.flatten(0, 2).clone(),
        _proof(chosen, *bank[1:4]),
        _proof(plan, *bank[:5]),
    )


def _run(net, x, fixed, drop, work, *, direct=False, mutate=False):
    require(x.shape == (1, FULL) and (not direct or not drop), "bad history")
    if direct:
        past = net.commit(x[:, :PREFIX])
    else:
        head = net.commit(x[:, :EDGE])
        past = net.commit(
            x[:, EDGE:PREFIX], state=_scale(head, EDGE, 0.0 if drop else 1.0)
        )
    work["committed"] += PREFIX
    recent = _writes(past, drop)
    work["reconstructed"] += PREFIX
    hidden, pages, packet = _decode(net, x, past, fixed, drop, False, work)
    blank, checks, zero = _decode(net, x, past, fixed, drop, True, work)
    require(pages == checks, "linear ablation changed the exact input")
    if mutate:
        j = 161
        altered = x.clone()
        altered[0, PREFIX + j] = (x[0, PREFIX + j] + 1) % net.cfg.text_vocab
        after, _, _ = _decode(net, altered, past, fixed, drop, False, work)
        # A causal reader cannot use the current target before predicting it.
        require(
            torch.equal(after[: j + 1], hidden[: j + 1]),
            "future ID affected prediction",
        )
        work["mutations"] += 1
    return hidden, (recent, pages, zero, _proof(blank)), packet


def _call(net, h, work):
    raw = net.logits(h)
    require(
        raw.dtype == torch.float32
        and raw.shape == (64, net.cfg.text_vocab)
        and torch.isfinite(raw).all(),
        "invalid vocabulary tile",
    )
    work["tiles"] += 1
    work["vocab_rows"] += 64
    return raw


def _project(net, representations, views, order, old, work):
    absent = np.ones(net.cfg.text_vocab, dtype=np.bool_)
    for seq in views:
        absent[seq[0, :CUT].numpy()] = False
    y = views[0][0, -TARGETS:]
    active = absent[y.numpy()]
    values, agreement = [], []
    for k in (1, 2):
        same = (order[0] + EDGE // 16 == order[k]).all(-1).repeat_interleave(32)
        agreement.append(same)
    for start in range(0, TARGETS, 64):
        tile = slice(start, start + 64)
        raw = [_call(net, h[tile], work) for h in representations]
        for k in (1, 2):
            # Check whenever the historical native route already had these exact pages.
            nll = F.cross_entropy(raw[k], y[tile], reduction="none").numpy()
            keep = agreement[k - 1][tile].numpy()
            require(
                np.array_equal(nll[keep], old[k, 0, 1, tile][keep]),
                "matched historical pointer-free likelihood changed",
            )
        values.append(terms(*(x.numpy() for x in raw), y[tile].numpy(), absent))
        del raw
    return np.concatenate(values), active, [int(s.sum()) for s in agreement]


@torch.inference_mode()
def measure(net, source, routes, old, audit):
    c = net.cfg
    require(
        torch.is_autocast_enabled("cpu")
        and torch.get_autocast_dtype("cpu") == torch.bfloat16
        and not torch.is_autocast_cache_enabled()
        and torch.get_num_threads() == 1
        and not net.training
        and c.rounds == 2
        and not c.hierarchy
        and c.alignment
        and c.correction == "surviving"
        and c.retrieval == "lexical"
        and c.location == "local"
        and c.decoder == "ar"
        and len(net.encoder) == 1
        and net.encoder[0].window == 256
        and c.max_seq >= FULL
        and c.text_vocab == TEXT,
        "wrong F2 evaluation",
    )
    views = tuple(
        torch.from_numpy(np.frombuffer(v, dtype="<u4").astype(np.int64))[None]
        for v in source[1:]
    )
    a, b = views
    require(
        len(source) == 3
        and len(source[0]) == 4 * (FULL - EDGE)
        and source[0] == source[1][4 * EDGE :] == source[2][4 * EDGE :]
        and source[1][4 * CUT :] == source[2][4 * CUT :]
        and source[1] != source[2]
        and all(
            x.shape == (1, FULL) and x.min() >= 0 and x.max() < c.text_vocab
            for x in views
        )
        and old.dtype == np.float32
        and old.shape == (3, 2, 2, TARGETS),
        "unmatched cases",
    )
    work = Counter()
    order = torch.tensor(routes, dtype=torch.long)
    require(order.shape == (3, 8, 2), "incomplete native routes")
    fixed = order[:1] + EDGE // 16
    baseline, unchanged, reset = _run(net, a, fixed, EDGE, work, mutate=audit)
    hs = [baseline]
    for x in views:
        out, control, packet = _run(net, x, fixed, 0, work, mutate=audit)
        require(
            control == unchanged,
            "recent writes, ordered pages or linear ablation changed",
        )
        hs.append(out)
        if audit:
            other, extra, check = _run(net, x, fixed, 0, work, direct=True)
            require(
                extra == control and check == packet and torch.equal(other, out),
                "split and direct prefill differ",
            )
    if audit:
        other, extra, check = _run(net, b, fixed, EDGE, work)
        require(
            extra == unchanged and check == reset and torch.equal(baseline, other),
            "opening affected the reset reader",
        )
    observations = _project(net, hs, views, order, old, work)
    require(dict(work) == expected(audit), "unexpected number of operations")
    return observations
