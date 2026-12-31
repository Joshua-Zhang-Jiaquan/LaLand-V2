"""Score mechanical controls on the crossover panel, optionally paired with frozen F2."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from relay_transfer import panel, score
from . import METHODS, respond

SYMBOLIC = tuple("symbolic_" + k for k in METHODS)
NEURAL = (
    "actual",
    "intermediate",
    "fixed",
    "posterior",
    "literal",
    "fixed_commitment",
    "commitment",
)
HERE = Path(__file__).parent


def pin(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("bad evidence path")
    return sha256(path.read_bytes()).hexdigest()


def fingerprint():
    from bridge_probe import control, index
    from one_index import oracle

    refs = [
        HERE / "DESIGN.md",
        HERE / "__init__.py",
        Path(__file__),
        *[Path(m.__file__) for m in (panel, score, oracle, control, index)],
    ]
    return sha256("".join(map(pin, refs)).encode()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_neural(folder, report, expected):
    # No neural read until every response is fixed. Require the parent
    # regrade in addition to its independent publication receipt.
    from cue_mixture import stress_summary
    from relay_transfer.run import snapshot

    check(pin(report) == expected, "unexpected neural summary")
    ref = json.loads(report.read_bytes())
    raw, chain = snapshot(folder, ref["receipt"], False)
    check(
        raw[0] == ref["binding"]
        and raw[0]["panel"] == panel.PIN
        and raw[0]["registration"]["identity"]["arm"] == "F2"
        and raw[0]["registration"]["identity"]["step"] == 2048
        and chain.hexdigest() == ref["receipt"]
        and ref["metrics"] == stress_summary.summarize(raw[1:], extended=True),
        "unverified F2 predictions",
    )
    return tuple(stress_summary._freeze(v, NEURAL) for v in raw[1:])


def methods(answer, neural=None):
    out = {
        tag: getattr(answer, name) for tag, name in zip(SYMBOLIC, METHODS, strict=True)
    }
    if neural is not None:
        check(
            neural.address == answer.pair and neural.eligible == bool(answer.cue),
            "different support or trigger",
        )
        out.update({m: neural.predictions[m].ids for m in NEURAL})
    return out


def freeze():
    check(panel.registered() == panel.PIN, "unverified panel")
    fixed = tuple(respond(x) for x, _ in panel.cases())
    check(len(fixed) == 240, "incomplete symbolic outputs")
    receipt = sha256(json.dumps(fixed, separators=(",", ":")).encode()).hexdigest()
    return fixed, receipt


def responses(fixed, neural=None):
    check(
        len(fixed) == 240 and (neural is None or len(neural) == 240),
        "partial predictions",
    )
    outputs = [
        methods(v, None if neural is None else neural[i]) for i, v in enumerate(fixed)
    ]
    groups = {c: [] for c in panel.CONDITIONS}
    for row, values, (_, label) in zip(fixed, outputs, panel.cases(), strict=True):
        groups[label.condition].append((row, values, label))
    return groups


def slice_stats(rows, name):
    out = [v[name] for _, v, _ in rows]
    labels = [x for _, _, x in rows]
    stats = dict(
        abstentions=sum(not x for x in out),
        partial=sum(0 < len(x) < 4 for x in out),
        complete=sum(len(x) == 4 for x in out),
    )
    for role in score.ROLES:
        stats[role] = int(
            sum(
                len(x) == 4 and x == getattr(y, role)
                for x, y in zip(out, labels, strict=True)
            )
        )
    if labels and labels[0].answer:
        check(all(x.answer for x in labels), "mixed labels")
        stats["exact"] = int(
            sum(x == y.answer for x, y in zip(out, labels, strict=True))
        )
        stats["first"] = int(
            sum(x[:1] == y.answer[:1] for x, y in zip(out, labels, strict=True))
        )
    return stats


def summary(rows, names):
    return dict(
        count=len(rows),
        active=sum(bool(r.cue) for r, _, _ in rows),
        full_tail=sum(bool(x.tail) for _, _, x in rows),
        methods={name: slice_stats(rows, name) for name in names},
    )


def primary(rows, names):
    check(
        [(r.family, r.x, r.q) for _, _, r in rows]
        == [(f, x, q) for f in range(32) for x in (0, 1) for q in (0, 1)],
        "unexpected crossover",
    )
    weights = score._weights()

    def both(values):
        return np.asarray(values, dtype=bool).reshape(32, 2, 2).all(1)

    successes = {k: both([v[k] == r.answer for _, v, r in rows]) for k in names}
    eligible = both(
        [bool(r.cue) and set(r.pair) == set(x.required) for r, _, x in rows]
    )
    tail = both([bool(x.tail) for _, _, x in rows])
    slices = {
        "both_complete_active": eligible,
        "both_complete_active_with_tail": eligible & tail,
        "both_complete_active_no_tail": eligible & ~tail,
    }
    result = {
        k: dict(
            exact_both=int(z.sum()),
            rate=float(z.mean()),
            ci95=score._ci(z, weights),
            **{s: score._conditional(z, flag) for s, flag in slices.items()},
        )
        for k, z in successes.items()
    }
    comparisons = [
        (a, b)
        for a, b in (
            ("symbolic_continuation", "symbolic_fixed"),
            ("symbolic_continuation", "symbolic_veto_fixed"),
            ("commitment", "symbolic_veto_fixed"),
            ("commitment", "symbolic_continuation"),
            ("commitment", "symbolic_fixed"),
            ("commitment", "fixed_commitment"),
            ("commitment", "posterior"),
        )
        if a in names and b in names
    ]
    effects = {
        a + "_minus_" + b: score._change(successes[a], successes[b], weights)
        for a, b in comparisons
    }
    return dict(families=32, key_pairs=64, methods=result, effects=effects)


def evaluate(folder=None, report=None, expected=None):
    check(
        (folder is None) == (report is None) == (expected is None),
        "missing paired input",
    )
    fixed, receipt = freeze()
    neural = None
    if folder is not None:
        reference = json.loads((HERE / "evidence/synthetic.json").read_bytes())
        check(
            reference["panel"] == panel.PIN
            and reference["mechanical_decisions"] == receipt
            and reference["implementation"] == fingerprint()
            and reference["f2"] is None,
            "unverified symbolic decisions",
        )
        neural = load_neural(folder, report, expected)
    groups = responses(fixed, neural)
    main = groups["main"]
    names = tuple(main[0][1])
    supported = [t for t in main if t[0].cue and set(t[0].pair) == set(t[2].required)]
    return dict(
        panel=panel.PIN,
        split="synthetic-development",
        implementation=fingerprint(),
        f2=expected,
        mechanical_decisions=receipt,
        conditions={k: summary(rows, names) for k, rows in groups.items()},
        primary=primary(main, names),
        active_complete={
            name: summary([t for t in supported if bool(t[2].tail) == flag], names)
            for name, flag in (("tail", True), ("no_tail", False))
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "report"):
        cli.add_argument("--" + k, type=Path)
    cli.add_argument("--expected")
    print(
        json.dumps(
            evaluate(**vars(cli.parse_args())),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
