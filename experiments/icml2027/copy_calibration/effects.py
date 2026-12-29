"""Offline paired effects of block-level abstention on the protected route."""

from collections import Counter
import numpy as np

from chain_dev import language
from content_reader import panel
from data import check
from evaluation import linked
from selector_stability import bounds, text
from shared_dev import summary as paired


# Two pairs of existing scores are fed to the original four-column bootstrap.
CELLS = dict(
    lexical_neural="lexical",
    lexical_copy="always",
    protected_neural="protected",
    protected_copy="calibrated",
)
EFFECTS = dict(
    copy_protected="minus_protected",
    route_copy="minus_always",
    protected_copy_minus_lexical_neural="minus_lexical",
)


def labels(node):
    if "metrics" in node:
        return dict(
            documents=node["documents"],
            queries=node["queries"],
            metrics={
                k: dict(
                    cells={name: v["cells"][slot] for slot, name in CELLS.items()},
                    calibrated={name: v["contrasts"][slot] for slot, name in EFFECTS.items()},
                )
                for k, v in node["metrics"].items()
            },
        )
    return {k: labels(v) for k, v in node.items()}


def answer(lexical, protected, decision, stats):
    check(
        type(decision) is bool and lexical["tokens"] == protected["tokens"], "invalid paired answer"
    )
    base = protected["native"]
    always = protected["mixed"]
    selected = always if decision else base
    stats.update(
        queries=1,
        accepted=int(decision),
        protected=base["exact"],
        always=always["exact"],
        calibrated=selected["exact"],
        lexical=lexical["native"]["exact"],
        wins=int(selected["exact"] > base["exact"]),
        losses=int(selected["exact"] < base["exact"]),
        correct_address_accepted=int(decision and protected["addressed"]),
        correct_address_skipped=int(not decision and protected["addressed"]),
    )
    return (
        dict(tokens=lexical["tokens"], native=lexical["native"], mixed=always),
        dict(tokens=protected["tokens"], native=base, mixed=selected),
    )


def generation(lexical, protected, switches):
    """All 752 switches are fixed on committed prefixes before scoring any benefit."""
    check(
        len(switches) == 752 and all(type(v) is bool for v in switches), "wrong decision inventory"
    )
    stream = iter(switches)
    pairs = [dict(linked=[], single=[]) for _ in range(2)]
    tasks = {t: Counter() for t in linked.TASKS}
    layouts = {k: Counter() for k in panel.CONDITIONS}
    for a, b in zip(lexical["linked"], protected["linked"], strict=True):
        meta = {k: v for k, v in a.items() if k != "answers"}
        check(meta == {k: v for k, v in b.items() if k != "answers"}, "changed linked input")
        group = tasks[a["task"]]
        answers = [
            answer(x, y, next(stream), group)
            for x, y in zip(a["answers"], b["answers"], strict=True)
        ]
        for i, out in enumerate(pairs):
            out["linked"].append(dict(meta, answers=[q[i] for q in answers]))
    for a, b in zip(lexical["single"], protected["single"], strict=True):
        check(
            a["identity"] == b["identity"]
            and set(a["scores"]) == set(b["scores"]) == set(panel.CONDITIONS),
            "changed single-key input",
        )
        scores = {
            k: answer(a["scores"][k], b["scores"][k], next(stream), layouts[k])
            for k in panel.CONDITIONS
        }
        for i, out in enumerate(pairs):
            out["single"].append(
                dict(identity=a["identity"], scores={k: v[i] for k, v in scores.items()})
            )
    check(
        next(stream, None) is None
        and sum(x["queries"] for x in tasks.values()) == 512
        and all(x["queries"] == 40 for x in layouts.values()),
        "unpaired answer inventory",
    )
    link, single = paired.panels(*pairs)
    return dict(tasks=tasks, conditions=layouts, linked=labels(link), single=labels(single))


def document(lexical, protected, mass, matched, top, labels, use, keep):
    """Bound the gated NLL difference using only document sums and the observed support."""
    check(
        lexical["fingerprint"] == protected["fingerprint"]
        and lexical["suffix"] == protected["suffix"],
        "changed text pairing",
    )
    original = {
        k: v
        for k, v in protected.items()
        if k not in ("changed_companion", "native_nll", "mixed_nll", "inactive_nll")
    }
    text.verify_doc(original, mass, matched, top, labels, use)
    check(keep.shape == (8,) and keep.dtype == bool, "one choice per block")
    limits = bounds.bound(
        mass.ravel(),
        matched.ravel(),
        np.repeat(keep, 4),
        protected["delta"],
        protected["native_active"],
    )
    lo, hi = limits.lower, limits.upper
    check(lo <= hi + 1e-8 and hi <= limits.address_ceiling + 1e-8, "invalid document limits")
    if not keep.any():
        check(lo == hi == 0.0, "idle gate changed text")
    if keep.all():
        check(lo == hi == protected["delta"], "all-on gate mismatch")
    a, b = lexical["native_nll"], protected["native_nll"]
    effects = {
        name: [(lo + shift) / 256, (hi + shift) / 256]
        for name, shift in (
            ("minus_protected", 0.0),
            ("minus_lexical", b - a),
            ("minus_always", -protected["delta"]),
            ("full_nll", b),
        )
    }
    return dict(
        effects=effects,
        active_blocks=int(keep.sum()),
        touched=int((mass[keep] > 0).sum()),
        supported=limits.supported,
        wrong_top=int(((top[keep] >= 0) & (top[keep] != labels[keep])).sum()),
        correct_top=int((top[keep] == labels[keep]).sum()),
        miss_penalty=limits.miss_penalty,
        ceiling=limits.address_ceiling,
    )


def samples(x, ids):
    """Keep identification widths and paired sampling uncertainty separate."""
    return text.interval(x[..., 0], x[..., 1], ids)


def natural(rows):
    ids = np.random.default_rng(language.SEED).integers(0, 64, size=(4, language.DRAWS, 64))
    matrices = {}
    table = {}
    for cap in (4096, 16384):
        part = rows[str(cap)]
        check(len(part) == 256, "natural document inventory")
        m = {}
        intervals = {}
        for name in ("minus_protected", "minus_lexical", "minus_always", "full_nll"):
            x = np.asarray([row["effects"][name] for row in part], dtype=np.float64).reshape(
                4, 64, 2
            )
            check(
                np.isfinite(x).all() and (x[..., 0] <= x[..., 1] + 1.0e-10).all(), "invalid limits"
            )
            m[name] = x
            intervals[name] = dict(
                overall=samples(x, ids),
                domains={
                    domain: samples(x[j : j + 1], ids[j : j + 1])
                    for j, domain in enumerate(language.DOMAINS)
                },
            )
        matrices[cap] = m
        table[str(cap)] = dict(
            documents=256,
            tokens=65536,
            blocks=2048,
            affected_documents=sum(int(v["active_blocks"] > 0) for v in part),
            ambiguous_documents=int((np.diff(m["minus_protected"], axis=-1) > 1e-10).sum()),
            **{
                k: sum(v[k] for v in part)
                for k in ("active_blocks", "touched", "supported", "correct_top", "wrong_top")
            },
            **{k: sum(v[k] for v in part) / 65536 for k in ("miss_penalty", "ceiling")},
            effects=intervals,
        )
    # For interval-valued paired differences, subtract the other endpoint on each document.
    shifts = {k: samples(x - matrices[16384][k][..., ::-1], ids) for k, x in matrices[4096].items()}
    return dict(lengths=table, short_minus_full=shifts)
