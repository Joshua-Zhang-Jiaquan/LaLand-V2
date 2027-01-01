"""Check the public count-by-state aggregate and render its paired comparisons."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

from restart_audit import check, digest, file_hash

HERE = Path(__file__).resolve().parent
PREVIOUS = "7d87596fca899d42940e86d2de31e6e2b85cb8709198b83c17078a9927a2b55f"
SOURCES = ("capture.py", "effects.py", "records.py", "observation.py", "report.py")
STAGES = ("earlier", "primary", "change")
PARTS = ("all", "first", "later")
MODES = {"live": "With copying", "off": "Without copying"}
CELLS = {"full": "F", "half": "H", "cross": "X", "count": "C"}
LOSSES = {**CELLS, **{k + "_exchanged": label + " exchanged" for k, label in CELLS.items()}}
EFFECTS = {
    "interaction": "Extra count benefit at half weight",
    "count_full": "Count benefit at full weight (F − X)",
    "count_half": "Count benefit at half weight (C − H)",
    "decay_full": "Half-weight benefit at original count (F − C)",
    "decay_reduced": "Half-weight benefit at reduced count (X − H)",
    "identity": "Exchange penalty for X",
    "identity_half": "Exchange penalty for H",
    "identity_gain": "Extra exchange penalty for H over X",
}
DIFF = (
    ("count_full", "full", "cross"),
    ("count_half", "count", "half"),
    ("decay_full", "full", "count"),
    ("decay_reduced", "cross", "half"),
    ("interaction", "count_half", "count_full"),
    ("interaction", "decay_reduced", "decay_full"),
    ("identity", "cross_exchanged", "cross"),
    ("identity_half", "half_exchanged", "half"),
    ("identity_gain", "identity_half", "identity"),
)
REPEATED = {
    **{k: k for k in LOSSES if not k.startswith("cross")},
    "count_half": "vs_count",
    "decay_full": "state_only",
    "identity_half": "identity",
}
SIGNS = ("positive", "negative", "ties")
EPS = 1e-12


def _fields(d, keys):
    check(type(d) is dict and set(d) == set(keys), "missing or unexpected fields")


def _read(path, pin):
    def unique(items):
        obj = dict(items)
        check(len(obj) == len(items), "duplicate field")
        return obj

    check(path.is_file() and not path.is_symlink(), "untrusted file")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "wrong archive")
    obj = json.loads(raw, object_pairs_hook=unique)
    digest(obj)  # Reject nonfinite values anywhere, including opaque endpoint metadata.
    return obj


def _values(x):
    return x["mean"], x["by_domain"]["en"], x["by_domain"]["math"]


def _equal(a, b):
    check(abs(a - b) <= EPS, "inconsistent means or intervals")


def _leaf(x, absolute):
    _fields(x, ("mean", "ci95", "by_domain", *SIGNS))
    _fields(x["by_domain"], ("en", "math"))
    check(type(x["ci95"]) is list and len(x["ci95"]) == 2, "invalid interval")
    counts = [x[k] for k in SIGNS]
    check(
        all(type(n) is int and n >= 0 for n in counts) and sum(counts) == 36, "invalid pair counts"
    )
    values = (*_values(x), *x["ci95"])
    check(
        all(type(v) is float and math.isfinite(v) for v in values) and x["ci95"][0] <= x["ci95"][1],
        "invalid loss or interval",
    )
    mean, en, maths = _values(x)
    _equal(mean, (3 * en + 33 * maths) / 36)
    if absolute:
        check(min(values) >= 0 and x["negative"] == 0, "negative absolute loss")
    # The bootstrap uses convex, stratified weights. Allow rounding at the tie boundary.
    for sign, n in ((1, x["positive"]), (-1, x["negative"])):
        signed = [sign * v for v in values]
        check(
            n >= sum(v > EPS * 1.000001 for v in signed[1:3])
            and (n or max(signed) <= EPS * 1.000001)
            and (n < 36 or min(signed) >= EPS * 0.999999),
            "pair signs contradict aggregate",
        )


def _difference(d, left, right):
    for x, a, b in zip(_values(d), _values(left), _values(right), strict=True):
        _equal(x, a - b)
    # Opposite signs guarantee a strict sign on their paired difference.
    for pos, neg in (("positive", "negative"), ("negative", "positive")):
        check(
            left[pos] + right[neg] <= 36 + d[pos]
            and right[pos] + d[pos] <= 36 + left[pos]
            and left[pos] + d[neg] <= 36 + right[pos],
            "impossible paired signs",
        )


def _anchor(row, old, prefix):
    for name, earlier in REPEATED.items():
        x, y = row[prefix + name], old[prefix + earlier]
        check(all(x[k] == y[k] for k in SIGNS), "changed historical signs")
        for a, b in zip((*_values(x), *x["ci95"]), (*_values(y), *y["ci95"]), strict=True):
            _equal(a, b)
    # Published paired contrasts also constrain means, but marginal limits cannot
    # reconstruct a paired interval or the exact signs of a difference.
    for key, left, right in (
        ("vs_full", "full", "half"),
        ("full_identity", "full_exchanged", "full"),
        ("count_identity", "count_exchanged", "count"),
    ):
        _difference(old[prefix + key], row[prefix + left], row[prefix + right])


def arithmetic(results, historical):
    """Check every published region and the strict lower-limit decisions."""
    _fields(results, (*STAGES, "criteria"))
    keys = [f"{mode}.{key}" for mode in MODES for key in (*LOSSES, *EFFECTS)]
    for stage in STAGES:
        panel = results[stage]
        _fields(panel, PARTS)
        for part in PARTS:
            row = panel[part]
            _fields(row, keys)
            for k in keys:
                _leaf(row[k], stage != "change" and k.split(".")[1] in LOSSES)
            for mode in MODES:
                prefix = mode + "."
                for terms in DIFF:
                    _difference(*(row[prefix + k] for k in terms))
                _anchor(row, historical[stage][part], prefix)
        for key in keys:
            for total, first, later in zip(*(_values(panel[p][key]) for p in PARTS), strict=True):
                _equal(total, (first + 31 * later) / 32)
    for part in PARTS:
        for key in keys:
            _difference(*(results[s][part][key] for s in ("change", "primary", "earlier")))

    def positive(key):
        return results["primary"]["all"]["live." + key]["ci95"][0] > 0

    flags = dict(
        interaction=positive("interaction"),
        count_only=positive("count_full"),
        half_at_both=positive("decay_full") and positive("decay_reduced"),
    )
    check(digest(results["criteria"]) == digest(flags), "incorrect decision")
    return flags


def audit(path, sha):
    """Check the aggregate. The capture reviewer verifies the endpoint receipts separately."""
    record = _read(path, sha)
    fixed = dict(
        version="count-cross-v1",
        primary=11394,
        earlier=10882,
        seed=42,
        arm="F2",
        draws=10000,
        pairs=36,
        domains=dict(en=3, math=33),
        targets=18432,
        split="scheduled_training",
        eligible_for_selection=False,
        previous=PREVIOUS,
        design=file_hash(HERE / "DESIGN.md"),
        code={name: file_hash(HERE / name) for name in SOURCES},
    )
    _fields(record, (*fixed, "endpoints", "results"))
    check(digest({k: record[k] for k in fixed}) == digest(fixed), "wrong population or source")
    _fields(record["endpoints"], ("10882", "11394"))
    check(all(type(v) is dict for v in record["endpoints"].values()), "invalid endpoint object")
    previous = _read(HERE.parent / "aged_linear/comparison.json", PREVIOUS)
    check(
        previous["code"]["paired"] == file_hash(HERE.parent / "reader_transfer_131/effects.py"),
        "changed paired estimator",
    )
    results = record["results"]
    return results, arithmetic(results, previous["results"])


def _fmt(v):
    return f"{v:+.2e}" if 0 < abs(v) < 1e-6 else f"{v:+.6f}"


def _display(x):
    lo, hi = map(_fmt, x["ci95"])
    return f"{_fmt(x['mean'])} [{lo}, {hi}]"


def render(path, sha):
    results, flags = audit(path, sha)
    primary = results["primary"]["all"]
    yield "# Does the decoder count matter more at half state weight?"
    yield ""
    verdict = "exceeded zero" if flags["interaction"] else "did not exceed zero"
    yield (
        f"At step 11,394 with copying, the paired interaction was **{_display(primary['live.interaction'])}** "
        f"nats per target. Its lower 95% limit {verdict}. The interaction measures how much more "
        "the reduced count helps at half weight than at full weight, (C − H) − (F − X)."
    )
    yield ""
    yield (
        "F and X retain the full older state. C and H halve it after position 65,536. "
        "F and C use the original decoder count. X and H subtract 32,768 from that count. "
        "X is the only cell added to the [earlier study](../aged_linear/TABLES.md)."
    )
    yield ""
    positive = sum(primary[k]["ci95"][0] > 0 for k in ("live.decay_full", "live.decay_reduced"))
    yield (
        "The [secondary checks](DESIGN.md) require strictly positive lower limits. "
        f"Reducing the count at full weight {'met' if flags['count_only'] else 'did not meet'} this criterion. "
        f"Halving the state met it at {positive} of the two counts. Both are required."
    )
    yield ""
    yield "| Step 11,394 with copying | All targets [95% CI] | English | Math | Block start | Later | + / − / tied |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for key, label in EFFECTS.items():
        k = "live." + key
        x = primary[k]
        _, en, maths = _values(x)
        first, later = (results["primary"][s][k]["mean"] for s in PARTS[1:])
        signs = " / ".join(str(x[n]) for n in SIGNS)
        yield (
            f"| {label} | {_display(x)} | {_fmt(en)} | {_fmt(maths)} | "
            f"{_fmt(first)} | {_fmt(later)} | {signs} |"
        )
    yield ""
    yield (
        "Loss is lower when predictions improve. A positive benefit means lower loss after the change. "
        "Exchange penalties are loss on exchanged histories minus intact loss. They do not measure "
        "gains over a shorter reader. Paired change is step 11,394 minus step 10,882."
    )
    for mode, title in MODES.items():
        yield ""
        yield "## " + title
        yield ""
        yield "| All targets, nats per target [95% CI] | Step 10,882 | Step 11,394 | Paired change |"
        yield "|---|---:|---:|---:|"
        for key, label in (LOSSES | EFFECTS).items():
            cells = [_display(results[s]["all"][mode + "." + key]) for s in STAGES]
            yield "| " + " | ".join([label, *cells]) + " |"
    yield ""
    yield (
        "Both F2 snapshots precede these scheduled training examples. The same 18,432 targets "
        "come from 36 reciprocal pairs. Intervals use 10,000 paired draws within three English "
        "and 33 math pairs, with seed 42. Signs count pairs with ties within 10⁻¹². "
        "Math dominates this repeatedly examined panel. Intervals omit multiplicity and seed variation. "
        "These exploratory results cannot support model selection or held-out claims. "
        "The [aggregate](comparison.json) includes all domain and slot summaries."
    )
    yield ""
    yield f"Aggregate SHA-256 `{sha}`."


def main(argv=None):
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--sha256", required=True)
    print("\n".join(render(HERE / "comparison.json", cli.parse_args(argv).sha256)))


if __name__ == "__main__":
    main()
