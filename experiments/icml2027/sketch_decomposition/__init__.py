"""Paired address, coefficient and external lookup contrasts on aligned histories."""

import numpy as np

from sketch_report import _check, _panel, _record
from width_trial import _bootstrap, _DOMAINS, _DRAWS, _means, _positive, _SEED

from .report import _READERS, render

__all__ = ["summarize", "render"]

_MASKS = ("early", "recent", "unseen", "changed", "postings", "found_f", "found_r")
_DIFFS = (("FF", "RF"), ("FR", "RR"), ("PF", "RF"), ("PR", "RR"),
          ("FF", "FR"), ("RF", "RR"), ("L4", "L"), ("S4", "S"),
          ("F4", "FF"), ("R4", "RR"))
_NAMES = (*(f"{a}-{b}" for a, b in _DIFFS), "(R4-RR)-(F4-FF)",
          "(R4-RR) × early", "((R4-RR)-(F4-FF)) × early")
_PAIRS = (("RF", "FF"), ("RR", "FR"), ("RR", "FF"), ("RR", "R4"))


def _validate(loss, hit, m):
    total = m["early"].astype(np.uint8) + m["recent"] + m["unseen"]
    _check((total == 1).all(), "early, recent and unseen must partition all targets")
    _check(not (m["postings"] & ~m["changed"]).any(), "postings differ with unchanged keys")
    same_posts, same_keys = ~m["postings"], ~m["changed"]
    _check(np.array_equal(m["found_f"][same_posts], m["found_r"][same_posts]),
           "target membership differs with identical postings")
    for measure, panel in (("loss", loss), ("hit", hit)):
        for coeff in "FR":
            fixed, revised, placebo = (panel[x + coeff] for x in "FRP")
            _check(np.array_equal(fixed[same_posts], revised[same_posts]),
                   f"{measure} differs with identical postings at {coeff} coefficients")
            # F and R already agree wherever keys match. P must agree there too.
            _check(np.array_equal(fixed[same_keys], placebo[same_keys]),
                   f"placebo {measure} differs with identical keys at {coeff} coefficients")


def _effects(loss, early):
    differences = [loss[a] - loss[b] for a, b in _DIFFS]
    interaction = differences[9] - differences[8]
    # Every column has the same document denominator, including both early terms.
    differences.extend((interaction, differences[9] * early, interaction * early))
    docs = np.column_stack([d.mean(axis=1) for d in differences])
    _check(np.isfinite(docs).all(), "nonfinite document contrast")
    address = (docs[:, 0] + docs[:, 1]) * .5
    weights = (docs[:, 4] + docs[:, 5]) * .5
    total = (loss["FF"] - loss["RR"]).mean(axis=1)
    _check(np.allclose(address + weights, total, atol=1e-13, rtol=1e-13),
           "address and coefficient contributions fail to sum to FF-RR")
    shapley = dict(address=_means(address), weights=_means(weights), total=_means(total))

    critical, effects = _bootstrap(docs, len(_NAMES))
    for i, (name, row) in enumerate(zip(_NAMES, effects, strict=True), start=1):
        row.update(number=i, contrast=name)
    checks = dict(address=all(_positive(e) for e in effects[:4]),
                  distant_lookup=_positive(effects[9]) and _positive(effects[11]))
    return dict(critical=critical, effects=effects, checks=checks, shapley=shapley)


def _by_domain(fn, *values):
    row = fn(*values)
    row["domains"] = {d: fn(*(x[i::4] for x in values)) for i, d in enumerate(_DOMAINS)}
    return row


def _reader(loss, hit):
    nll = float(loss.mean())
    _check(np.isfinite(nll), "nonfinite mean loss")
    return dict(targets=hit.size, nll=nll, hits=int(hit.sum()), hit_rate=float(hit.mean()))


def _paired(loss, hit, baseline, other_hit, selected):
    row = _record(loss, hit, other_hit, selected)
    count = row["targets"]
    control_hits = row["hits"] - row["wins"] + row["regressions"]
    gain = float((baseline[selected] - loss[selected]).mean()) if count else None
    _check(gain is None or np.isfinite(gain), "nonfinite conditional gain")
    row.update(control_hits=control_hits, control_hit_rate=control_hits / count if count else None,
               gain=gain)
    return row


def summarize(loss, hit, masks):
    """Return JSON-safe aggregates only. Each array is 64 documents by 256 targets."""
    loss = _panel(loss, _READERS, np.float64)
    hit = _panel(hit, _READERS, np.bool_)
    m = _panel(masks, _MASKS, np.bool_)
    _validate(loss, hit, m)
    stats = _effects(loss, m["early"])
    readers = {a: _by_domain(_reader, loss[a], hit[a]) for a in _READERS}
    groups = dict(all=np.ones_like(m["early"]), early=m["early"], recent=m["recent"],
                  unseen=m["unseen"], changed=m["changed"], postings=m["postings"],
                  f_only=m["found_f"] & ~m["found_r"], r_only=m["found_r"] & ~m["found_f"])
    coverage = {name: _by_domain(lambda x: dict(targets=int(x.sum())), mask)
                for name, mask in {**groups, **m}.items()}
    diagnostics = []
    for reader, control in _PAIRS:
        paired = {name: _by_domain(_paired, loss[reader], hit[reader], loss[control],
                                   hit[control], mask) for name, mask in groups.items()}
        diagnostics.append(dict(reader=reader, control=control, groups=paired))
    return dict(documents=64, targets=64 * 256, seed=_SEED, draws=_DRAWS, readers=readers,
                diagnostics=diagnostics, coverage=coverage, **stats)
