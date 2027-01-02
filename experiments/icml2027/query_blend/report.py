"""Check and print the public summaries without loading any prediction arrays."""

from math import fsum, isfinite

MODES = ("single", "intact")
SPARSE = ("credit.initial", "credit.final", "plain.initial", "plain.final")
PATHS = ("contextual", *SPARSE, *("mix." + k for k in SPARSE))
VIEWS = tuple((mode, k) for mode in MODES for k in PATHS)
DOMAINS = ("English", "Chinese", "math", "QA")
MIXED = ("mix.credit.final", "mix.credit.initial", "mix.plain.final", "mix.plain.initial")
CF, CI, PF, PI = MIXED
QUERY = ("contextual", *MIXED)
SINGLE = (("contextual", CF), (PF, CF), (CI, CF), ("credit.final", CF), (PI, PF))
PAIRS = (*((("single", k), ("intact", k)) for k in QUERY), None, None,
         *((("single", a), ("single", b)) for a, b in SINGLE))
CONTRASTS = (*(f"D({k})" for k in QUERY),
             f"D({CF}) − D(contextual)", f"D({CF}) − D({PF})",
             *(f"Single {a} → {b}" for a, b in SINGLE))
N = 64 * 256


def decisions(rows):
    """Only nonconstant loss effects enter the prespecified tests."""
    def material(i):
        r = rows[i - 1]
        return not r["descriptive"] and r["mean"] >= .01 and r["simultaneous"][0] > 0

    second = rows[1]
    return dict(useful_second_query=material(2),
                single_within_001=not second["descriptive"] and second["simultaneous"][1] < .001,
                meaningful_blend=material(8) and material(11),
                credit_specific=material(9),
                useful_external_second_read=material(10))


def _need(ok):
    if not ok:
        raise ValueError("Inconsistent paired query blend summary")


def _number(x):
    _need(type(x) in (int, float) and isfinite(x))
    return x


def _count(x, cap=N):
    _need(type(x) is int and 0 <= x <= cap)
    return x


def _close(x, y):
    _need(abs(_number(x) - _number(y)) <= 2e-12)


def _values(row):
    _need(set(row["domains"]) == set(DOMAINS))
    parts = tuple(_number(row["domains"][k]) for k in DOMAINS)
    _close(row["mean"], fsum(parts) / 4)
    return (row["mean"], *parts)


def _band(row, critical):
    lo, hi = row["pointwise"]
    _need(_number(lo) <= _number(hi))
    sd = _number(row["sd"])
    _need(sd >= 0 and row["descriptive"] is (sd == 0))
    if sd == 0:
        _close(lo, row["mean"])
        _close(hi, row["mean"])
        half = 0.
    else:
        half = _number(critical) * sd
    low, high = row["simultaneous"]
    _close(low, row["mean"] - half)
    _close(high, row["mean"] + half)


def _family(summary, metric, levels):
    block = summary[metric]
    rows = block["effects"]
    _need((block["documents"], block["targets"], block["draws"], block["seed"]) ==
          (64, N, 20000, 177313))
    _need([r["contrast"] for r in rows] == list(CONTRASTS))
    critical = block["critical"]
    if all(row["descriptive"] for row in rows):
        _need(critical is None)
    else:
        _need(_number(critical) > 0)
    hits = metric == "hit"
    observed = []
    for i, (row, pair) in enumerate(zip(rows, PAIRS, strict=True)):
        values = _values(row)
        _band(row, critical)
        win, tie, lose = (_count(row[k], 64) for k in ("wins", "ties", "losses"))
        _need(win + tie + lose == 64 and (win or row["mean"] <= 0)
              and (lose or row["mean"] >= 0))
        if pair is None:
            left, right = observed[1], observed[0 if i == 5 else 3]
            if hits:
                _need(row["fixed"] is None and row["broken"] is None)
        else:
            before, after = (levels[k] for k in pair)
            left, right = _values(before[metric]), _values(after[metric])
            if hits:
                left, right = right, left
                fixed, broken = _count(row["fixed"]), _count(row["broken"])
                common = after["correct"] - fixed
                _need(common == before["correct"] - broken and 0 <= common <= N - fixed - broken)
                _need(fixed >= win and broken >= lose)
        for actual, a, b in zip(values, left, right):
            _close(actual, a - b)
        if hits:
            # A document contributes an integral net count. For interactions
            # two such counts are differenced, so the possible range doubles.
            bound = 512 if pair is None else 256
            net = values[0] * N
            _need(net == int(net) and win - bound * lose <= net <= bound * win - lose)
        observed.append(values)


def _validate(summary):
    entries = summary["levels"]
    _need([(r["mode"], r["path"]) for r in entries] == list(VIEWS))
    levels = dict(zip(VIEWS, entries))
    for row in entries:
        _need(min(_values(row["loss"])) >= 0)
        mean, *domains = _values(row["hit"])
        _need(mean * N == _count(row["correct"]))
        _need(all(0 <= x <= 1 and x * (N // 4) == int(x * (N // 4)) for x in domains))
    for metric in ("loss", "hit"):
        _family(summary, metric, levels)
    checks = summary["checks"]
    _need(all(type(v) is bool for v in checks.values())
          and checks == decisions(summary["loss"]["effects"]))


def validate(summary):
    """Validate ordering, count identities, pooling, joint bounds and decisions."""
    try:
        _validate(summary)
    except (KeyError, TypeError, AttributeError, OverflowError) as ex:
        raise ValueError("Malformed paired query blend summary") from ex


def _span(bounds):
    return f"[{bounds[0]:+.7f}, {bounds[1]:+.7f}]"


def _table(lines, header):
    lines.extend(["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)])


def render(summary):
    """Render the two simultaneous families and their shared levels as Markdown."""
    validate(summary)
    out = [
        "# One or two neural queries with a fixed reader blend",
        "",
        "The 64 matched development histories contribute 256 predictions each. "
        "Each prediction uses the accepted prefix. Single uses one internal F2 query "
        "throughout the prompt and suffix. Intact uses both. Initial and final refer "
        "to the first and second external reads. Each mix combines 75% contextual "
        "and 25% transferred probability before computing loss or taking the greedy maximum.",
        "",
        "## Forecasts",
        "",
    ]
    _table(out, ("Mode", "Path", "Loss in nats", "Correct", "Hit fraction"))
    for row in summary["levels"]:
        out.append(f"| {row['mode']} | {row['path']} | {row['loss']['mean']:.7f} | "
                   f"{row['correct']:,} | {row['hit']['mean']:.7f} |")
    out.extend([
        "",
        "D is single minus intact loss or intact minus single hit fraction. "
        "Positive D favors the second neural query. For single-query comparisons, "
        "positive values favor the forecast on the right. Gains are decreases in "
        "loss or increases in greedy hit fraction. The two differences of D compare "
        "changes across forecasts and have no paired correction counts.",
        "",
        "Intervals use 20,000 paired document resamples within four domains. "
        "Each metric has its own simultaneous 95% family over twelve contrasts. "
        "The maximum absolute standardized deviation excludes constant contrasts. "
        "W/T/L counts documents with positive, zero and negative differences.",
    ])
    for metric, heading in (("loss", "Loss reduction in nats"), ("hit", "Gain in hit fraction")):
        block = summary[metric]
        z = block["critical"]
        note = "All contrasts are constant within domains." if z is None else f"Critical value {z:.7f}."
        out.extend(["", "## " + heading, "", note, ""])
        suffix = ("Fixed / lost",) if metric == "hit" else ()
        _table(out, ("Contrast", "Mean", "Joint 95%", "Pointwise 95%", "W/T/L", *suffix, *DOMAINS))
        for i, row in enumerate(block["effects"], start=1):
            label = f"{i}. {row['contrast']}" + (" (constant)" if row["descriptive"] else "")
            fields = [label, f"{row['mean']:+.7f}", _span(row["simultaneous"]), _span(row["pointwise"]),
                      f"{row['wins']}/{row['ties']}/{row['losses']}"]
            if metric == "hit":
                fields.append("—" if row["fixed"] is None else f"{row['fixed']} / {row['broken']}")
            fields.extend(f"{row['domains'][d]:+.7f}" for d in DOMAINS)
            out.append("| " + " | ".join(fields) + " |")
    out.extend([
        "", "## Loss criteria", "",
        "A material gain requires at least 0.01 nats and a positive joint lower bound. "
        "The single-query tolerance instead requires the joint upper bound below 0.001 nats. "
        "A contrast constant within domains cannot pass either criterion.", "",
    ])
    _table(out, ("Criterion", "Rows", "Met"))
    criteria = (
        ("Second neural query in the Credit blend", "2", "useful_second_query"),
        ("Single neural query within tolerance", "2", "single_within_001"),
        ("Single-query blend over both components", "8 and 11", "meaningful_blend"),
        ("Credit over Plain at the same blend weight", "9", "credit_specific"),
        ("Second external read in the Credit blend", "10", "useful_external_second_read"),
    )
    for label, rows, key in criteria:
        out.append(f"| {label} | {rows} | {'Yes' if summary['checks'][key] else 'No'} |")
    out.extend(["", "The results are conditional on these reused histories and fixed checkpoints. "
                "Changing the neural query count can change the reader's inputs and candidate set. "
                "This comparison does not establish training effects, latency or free generation quality.",
                ""])
    return "\n".join(out)
