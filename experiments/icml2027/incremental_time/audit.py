"""A dense FP64 audit outside the timed decoder calls."""

import math
import numpy as np
from suffix_cache.engine import check
from suffix_cache.oracle import _scan


def clean():
    """Independent non-repeating draw, sharing the remote fixture's RNG stream."""
    rng = np.random.Generator(np.random.PCG64(42))
    x = rng.integers(16, 8192, size=130816)
    y = rng.integers(16, 8192, size=64)
    z = np.concatenate((x, y))
    check(
        not any(_scan(z[:i]) for i in range(len(x), len(z))), "unexpected lexical cue"
    )
    return x.tolist(), y.tolist()


def distribution(emission, record, postings):
    """Recompute both mixtures from dense arrays with independent normalization."""
    e = emission
    logits = np.asarray(e.logits, dtype=np.float64)
    check(
        logits.ndim == 1 and len(logits) > 0 and np.isfinite(logits).all(),
        "invalid logits",
    )
    keep = float(e.log_keep)
    gate = np.exp(np.array([keep, e.log_copy], dtype=np.float64))
    check(abs(gate.sum() - 1) <= 1e-5, "unnormalized gate")
    gate /= gate.sum()
    base = np.exp(logits - logits.max())
    base *= gate[0] / base.sum()
    support = []
    if gate[1]:
        for idx, valid, score in zip(e.ids, e.valid, e.pointer, strict=True):
            if valid:
                check(0 <= idx < len(base), "invalid pointer")
                support.append((idx, math.exp(score)))
        norm = math.fsum(p for idx, p in support)
        check(abs(norm - 1) <= 1e-5, "unnormalized pointer")
        for idx, p in support:
            base[idx] += gate[1] * p / norm
    final = base.copy()
    check(record.lexical == bool(postings), "wrong cache activity")
    if postings:
        longest = max(k for _, _, k in postings)
        votes = [t for _, t, k in postings if k == longest]
        # Posterior mass of the half-cache / half-reader expert.
        w = 0.5 * math.exp(-float(np.logaddexp(-record.prior_log_odds, 0.0)))
        final *= 1 - w
        for t in votes:
            final[t] += w / len(votes)
    check(
        np.isfinite(final).all()
        and final.min() >= 0
        and max(abs(base.sum() - 1), abs(final.sum() - 1)) <= 1e-12
        and abs(-math.log(base[record.id]) - record.nll.base) < 1e-10
        and abs(-math.log(final[record.id]) - record.nll.posterior) < 1e-10
        and record.greedy == int(np.argmax(final)),
        "normalized greedy or likelihood mismatch",
    )
    return base, final


def compare(left, right):
    """Consume two equally shaped sequences of (emission, decision, postings)."""
    pairs = list(zip(left, right, strict=True))
    check(len(pairs) > 0, "empty check")
    stats = {
        k: 0
        for k in (
            "greedy_changes",
            "base_changes",
            "different_logits",
            "pointer_support_changes",
            "changed_decisions",
            "max_logit",
            "max_base_tv",
            "max_posterior_tv",
            "max_forced_base_delta",
            "max_forced_posterior_delta",
            "max_probability_delta",
            "max_pointer_delta",
            "max_pointer_gate_delta",
        )
    }
    for (a, u, p), (b, v, q) in pairs:
        check(
            p == q
            and u.position == v.position
            and u.id == v.id
            and a.logits.shape == b.logits.shape,
            "different visible input",
        )
        pa, fa = distribution(a, u, p)
        pb, fb = distribution(b, v, q)
        stats["greedy_changes"] += int(u.greedy != v.greedy)
        stats["base_changes"] += int(pa.argmax() != pb.argmax())
        stats["different_logits"] += int(a.logits.tobytes() != b.logits.tobytes())
        stats["pointer_support_changes"] += int((a.ids, a.valid) != (b.ids, b.valid))
        stats["changed_decisions"] += int(u != v)

        def pointer(e):
            return np.array(
                [
                    math.exp(k) if a else 0.0
                    for a, k in zip(e.valid, e.pointer, strict=True)
                ]
            )

        for key, delta in (
            ("max_logit", np.abs(a.logits.astype(np.float64) - b.logits).max()),
            ("max_base_tv", 0.5 * np.abs(pa - pb).sum()),
            ("max_posterior_tv", 0.5 * np.abs(fa - fb).sum()),
            ("max_probability_delta", np.abs(fa - fb).max()),
            ("max_forced_base_delta", abs(u.nll.base - v.nll.base)),
            ("max_forced_posterior_delta", abs(u.nll.posterior - v.nll.posterior)),
            ("max_pointer_delta", np.abs(pointer(a) - pointer(b)).max(initial=0)),
            (
                "max_pointer_gate_delta",
                abs(math.exp(a.log_copy) - math.exp(b.log_copy)),
            ),
        ):
            stats[key] = max(stats[key], float(delta))
    means = {}
    for key, j in (("native", 0), ("incremental", 1)):
        means[key] = {
            k: math.fsum(getattr(item[j][1].nll, k) for item in pairs) / len(pairs)
            for k in ("base", "posterior")
        }
    return dict(targets=len(pairs), means=means, **stats)
