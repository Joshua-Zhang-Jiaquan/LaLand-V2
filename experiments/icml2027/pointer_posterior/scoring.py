"""Causal sparse likelihood and independent full-vocabulary checks for a single suffix."""

from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F

from copy_state import check
from remote_cues.intervention import losses as deployed_reference
from .probability import select, observed, trajectory, combine, dense
from .network import encode


def compare_dense(raw, y, a, b, s, expected):
    """Use independent scatter-add distributions and a pooled sparse mixture."""
    v = raw.double().softmax(-1)
    main, alt = dense(v, a), dense(v, b)
    computed = torch.sigmoid(-s)[:, None] * main + torch.sigmoid(s)[:, None] * alt
    pooled = combine(v, a, b, s)
    error = float((computed - pooled).abs().max())
    norm = float((computed.sum(1) - 1).abs().max())
    check(error < 1e-12 and norm < 1e-12, "dense assembly or normalization mismatch")
    nats = 0.0
    for full, loss in zip((main, alt, pooled), expected, strict=True):
        truth = -full.gather(1, y[:, None]).squeeze(1).log()
        nats = max(nats, float((truth - loss).abs().max()))
    check(nats < 2e-5, "sparse and full probability disagree")
    return dict(probability_error=error, norm_error=norm, nats_error=nats)


@contextmanager
def traffic(cued):
    """Count decoder and vocabulary calls for one reference forward."""
    # Instrument the single private model, restoring instance-level dispatch on every exit.
    prior = {}
    counted = dict(denoise=0, logits=0, projected=0)
    try:
        for key in ("denoise", "logits"):
            check(key not in vars(cued), "pre-existing override")
            fn = getattr(cued, key)

            def measure(*args, _key=key, _fn=fn, **kw):
                counted[_key] += 1
                if _key == "logits":
                    counted["projected"] += args[0].size(0)
                return _fn(*args, **kw)

            setattr(cued, key, measure)
            prior[key] = fn
        yield counted
    finally:
        for name in prior:
            delattr(cued, name)


def full_terms(head, obj):
    a = head.terms(obj.main, obj.first)
    if obj.main is obj.alternate:
        return a, a
    b = head.terms(obj.alternate, obj.second)
    keep = ~obj.redirected
    check(
        all(torch.equal(u[keep], v[keep]) for u, v in zip(a, b, strict=True)),
        "unchanged pointer terms moved",
    )
    return a, b


def vocab_y(raw, truth):
    # Keep the native 64-token projection geometry while bounding live FP64 intermediates.
    values = []
    for logits, y in zip(raw.split(8), truth.split(8), strict=True):
        values.append(logits.double().log_softmax(-1).gather(1, y[:, None]).squeeze(-1))
    return torch.cat(values)


def scores(cued, obj, a, b):
    positions = torch.arange(256).reshape_as(obj.labels)
    scores = []
    head = cued.copy_head
    for tile in range(4):
        mask = positions // 64 == tile
        truth = obj.labels[mask]
        raw = cued.logits(obj.main[mask])
        # Exercise the deployed reader once on its own logits using the original tile.
        original = F.cross_entropy(
            head.combine(raw, obj.main, obj.first, mask), truth, reduction="none"
        )
        disabled = F.cross_entropy(raw, truth, reduction="none")
        exact = vocab_y(raw, truth)
        primary = observed(exact, select(a, obj.first, mask), truth)
        secondary = observed(exact, select(b, obj.second, mask), truth)
        scores.append(
            torch.stack([primary, secondary, original.double(), disabled.double()], 0)
        )
        del raw
    x = torch.cat(scores, dim=1).reshape(4, 8, 32)
    check(
        torch.isfinite(x).all()
        and x.min() >= -1e-10
        and torch.equal(x[0, ~obj.redirected[0]], x[1, ~obj.redirected[0]]),
        "changed matching losses",
    )
    return x.numpy()


def verify_baseline(raw, row):
    check(raw.shape == (4, 8, 32) and np.isfinite(raw).all(), "bad likelihood archive")
    data = torch.from_numpy(raw[2:]).permute(1, 2, 0).contiguous()
    for label, v in (("mean", data.mean(1)), ("first", data[:, 0])):
        check(
            torch.equal(
                v, torch.as_tensor(row["cued"][label], dtype=torch.float64)[:, 2]
            ),
            "deployed likelihood differs from original receipt",
        )


@torch.inference_mode()
def score(net, cued, x, row=None, *, audit=False):
    with traffic(cued) as calls:
        pack = encode(net, cued, x, audit=audit)
        a, b = full_terms(cued.copy_head, pack)
        raw = scores(cued, pack, a, b)
    check(
        calls == dict(denoise=1, logits=4, projected=256),
        "repeated decoder or output projection",
    )
    if row is not None:
        check(
            pack.redirected[0].tolist() == row["cued"]["redirected"], "wrong redirects"
        )
        verify_baseline(raw, row)
    result, odds = trajectory(raw[0], raw[1])
    report = dict(
        **calls,
        changed=int(pack.redirected.sum()),
        max_deployment_delta=float(np.abs(raw[0] - raw[2]).max()),
    )
    if audit:
        j = int(pack.redirected.long().argmax())
        report.update(audit_one(net, cued, x, pack, a, b, j, raw, result, odds))
    return raw, report


@torch.inference_mode()
def audit_one(net, cued, x, obj, a, b, j, raw, result, odds):
    labels = obj.labels
    sel = torch.zeros_like(labels, dtype=torch.bool)
    sel[0, j, :] = True
    truth = labels[sel]
    # A fresh reference forward verifies that observation did not perturb the primary path.
    from remote_cues.intervention import prepare

    _, pages, bank, h = prepare(cued, x, 256)
    check(
        torch.equal(pages, obj.primary_pages)
        and torch.equal(h, obj.main)
        and all(torch.equal(x, y) for x, y in zip(bank[5], obj.first, strict=True)),
        "independent cued computation disagrees",
    )
    reference = deployed_reference(
        cued, h, bank, labels, torch.ones_like(obj.redirected)
    )
    check(
        torch.equal(reference.double().permute(2, 0, 1), torch.from_numpy(raw[2:])),
        "dense baseline disagreement",
    )
    primary, other = select(a, obj.first, sel), select(b, obj.second, sel)
    # Preserve projection shape, including when a block straddles a tile boundary.
    tile = torch.arange(256).reshape_as(labels) // 64 == j // 2
    logits = cued.logits(obj.main[tile])[(j % 2) * 32 : (j % 2 + 1) * 32]
    peak = dict(probability_error=0.0, norm_error=0.0, nats_error=0.0)
    for u in range(0, 32, 4):
        part = slice(u, u + 4)

        def sliced(c):
            return type(c)(*[v[part] for v in c])

        audit = compare_dense(
            logits[part],
            truth[part],
            sliced(primary),
            sliced(other),
            torch.from_numpy(odds[j, part]),
            [
                torch.from_numpy(result[k][j, part])
                for k in ("cued", "alternate", "posterior")
            ],
        )
        for k, v in audit.items():
            peak[k] = max(peak[k], v)
    del logits
    offset = 32 * j + 11
    mutated = x.clone()
    mutated[:, -256 + offset :] = (mutated[:, -256 + offset :] + 1) % net.cfg.text_vocab
    after = encode(net, cued, mutated, audit=True)
    c, d = full_terms(cued.copy_head, after)
    keep = torch.arange(256).reshape_as(labels) <= offset
    # All logits are deterministic functions of these same hidden vectors and copy terms.
    for left, right in ((obj.main, after.main), (obj.alternate, after.alternate)):
        check(torch.equal(left[keep], right[keep]), "future affected hidden state")
    for left, right in ((a, c), (b, d)):
        check(
            all(
                torch.equal(v[keep], w[keep]) for v, w in zip(left, right, strict=True)
            ),
            "future affected pointer terms",
        )
    for left, right in ((obj.first, after.first), (obj.second, after.second)):
        check(
            torch.equal(left.ids[:, : j + 1], right.ids[:, : j + 1]),
            "future changed read addresses",
        )
    # Explicit posterior probability vector at the first edited label.
    mask = torch.zeros_like(labels, dtype=torch.bool)
    mask[0, j, 11] = True
    after_raw = scores(cued, after, c, d)
    _, after_odds = trajectory(after_raw[0], after_raw[1])
    check(
        np.array_equal(
            raw.reshape(4, -1)[:, :offset], after_raw.reshape(4, -1)[:, :offset]
        )
        and np.array_equal(
            odds.ravel()[: offset + 1], after_odds.ravel()[: offset + 1]
        ),
        "future changed earlier evidence or prior",
    )
    for attr in ("native_pages", "primary_pages"):
        check(
            torch.equal(
                getattr(obj, attr)[:, : j + 1], getattr(after, attr)[:, : j + 1]
            ),
            "future changed ordered pages",
        )

    def distribution(obs, p, q, odds):
        prior = torch.from_numpy(odds[j, 11:12])
        value = cued.logits(obs.main[tile])[((j % 2) * 32 + 11) : ((j % 2) * 32 + 12)]
        return combine(
            value.double().softmax(-1),
            select(p, obs.first, mask),
            select(q, obs.second, mask),
            prior,
        )

    check(
        torch.equal(
            distribution(obj, a, b, odds), distribution(after, c, d, after_odds)
        ),
        "future changed a predicted distribution",
    )
    return dict(**peak, dense_positions=32, mutations_checked=1, verified_primary=True)
