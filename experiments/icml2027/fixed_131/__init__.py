"""Track the same development histories while the training curriculum changes."""

from pathlib import Path

import numpy as np

from window_gain import ARMS, DRAWS, STRATA, cases, fractions, require, summary

HERE = Path(__file__).resolve().parent
DESIGN = "df198be89069ddc97f55e734a10485c59780d6c28470de22af76de14219b2706"
WIDTH = 131072
STEPS = {10882: 65536, 11394: WIDTH, 11650: 262144}
BASE = 10882
DOMAINS = STRATA[:2]
FAMILY = ("absolute", "change", "advantage", "interaction")
STATES = ("latest", "stale", "other")


def grid(step):
    require(type(step) is int and step in (11394, 11650), "unknown reading")
    return tuple(k for k in STEPS if k <= step)


def matched(before, after):
    """Reject a comparison of unlike targets, different probes or cropped roles."""
    for panel in ("rows", "constructed", "trials"):
        require(
            cases(before[panel], panel, WIDTH) == cases(after[panel], panel, WIDTH),
            "different 131K panels or order",
        )


def adjacent(fixed, primary, width):
    require(width in (65536, 262144), "no adjacent measurement")
    require(fixed["rows"] == primary["rows"], "changed ordinary evaluation")
    for packet, span in ((fixed, WIDTH), (primary, width)):
        cases(packet["constructed"], "constructed", span)
    for a, b in zip(fixed["constructed"], primary["constructed"], strict=True):
        require(
            all(a[k] == b[k] for k in ("suffix", "tokens", "bytes", "short")),
            "wrong targets or short prediction",
        )
    return (primary, fixed) if width < WIDTH else (fixed, primary)


def draws():
    rng = np.random.Generator(np.random.PCG64(42))
    weights = np.stack([fractions(20, rng) for _ in DOMAINS])
    require(
        weights.shape == (2, DRAWS, 20)
        and np.allclose(weights.sum(-1), 1, rtol=0, atol=1e-14),
        "samples",
    )
    return weights


def summarize(x, weights):
    require(x.shape == (2, 20) and np.isfinite(x).all(), "loss shape")
    boot = sum(w @ v for w, v in zip(weights, x, strict=True)) / 2
    return summary(x, boot, DOMAINS), boot


def slot(packet, path, column):
    values = [z[path][column] for z in packet["constructed"]]
    require(
        len(values) == 40 and all(type(x) is float for x in values),
        "invalid language column",
    )
    z = np.array(values, dtype=np.float64).reshape(2, 20)
    require(np.isfinite(z).all() and z.min() > 0, "invalid per-document loss")
    return z


def view(packet, path):
    full = slot(packet, path, "nll")
    first = slot(packet, path, "first")
    rest = (32 * full - first) / 31
    require(rest.min() > 0, "invalid remaining positions")
    return {"all": full, "first": first, "later": rest}


def subtract(left, right):
    require(set(left) == set(right) == {"all", "first", "later"}, "slot mismatch")
    return {k: v - right[k] for k, v in left.items()}


def split_summary(values, weights):
    return {k: summarize(v, weights)[0] for k, v in values.items()}


def contrasts(one0, two0, one1, two1, weights):
    """Each input holds 4K loss minus 131K loss. All comparisons use identical draws."""
    series = (two1, two1 - two0, two1 - one1, (two1 - two0) - (one1 - one0))
    boot = []
    out = {}
    for metric, x in zip(FAMILY, series, strict=True):
        row, b = summarize(x, weights)
        row["positive"] = int((x > 0).sum())
        row["negative"] = int((x < 0).sum())
        out[metric] = row
        boot.append(np.abs(b - row["mean"]))
    radius = float(np.quantile(np.max(np.stack(boot), axis=0), 0.95))
    for row in out.values():
        row["band95"] = [row["mean"] - radius, row["mean"] + radius]

    def positive(*keys):
        return all(out[k]["band95"][0] > 0 for k in keys)

    return dict(
        contrasts=out,
        radius=radius,
        absolute_supported=positive("absolute"),
        absolute_and_change=positive("absolute", "change"),
        two_read_advantage_and_change=positive("advantage", "interaction"),
    )


def edits(earlier, later):
    def state(z):
        require(z["latest"] + z["stale"] <= 1, "dual revision outcome")
        return 0 if z["latest"] else (1 if z["stale"] else 2)

    def counts(rows):
        return {
            k: sum(z[k] for z in rows)
            for k in ("latest", "stale", "exact", "removed", "unrelated")
        }

    def group(start, stop):
        old, new = earlier["trials"][start:stop], later["trials"][start:stop]
        table = [[0] * 3 for _ in STATES]
        for a, b in zip(old, new, strict=True):
            table[state(a)][state(b)] += 1
        return dict(
            start=counts(old),
            end=counts(new),
            transitions=table,
            learned=table[1][0] + table[2][0],
            lost=table[0][1] + table[0][2],
        )

    return dict(all=group(0, 40), english=group(0, 20), chinese=group(20, 40))


def report(panels, extras, step):
    """Summarize only authenticated reports on the common panel."""
    stops = grid(step)
    require(
        set(panels) == set(stops)
        and set(extras) == {k for k in stops if STEPS[k] != WIDTH}
        and all(set(x) == set(ARMS) for x in (*panels.values(), *extras.values())),
        "missing or extra treatment",
    )
    weights = draws()
    anchor = panels[BASE]["F1"]
    levels, changes, families, margins = {}, {}, {}, {}
    raw = {}
    for k in stops:
        levels[str(k)] = {}
        raw[k] = {}
        if k in extras:
            margins[str(k)] = {}
        for arm in ARMS:
            current = panels[k][arm]
            matched(anchor, current)
            short, full = view(current, "short"), view(current, "long")
            gains = subtract(short, full)
            raw[k][arm] = gains["all"]
            levels[str(k)][arm] = dict(
                nll_4k=summarize(short["all"], weights)[0],
                nll_131k=summarize(full["all"], weights)[0],
                gain=split_summary(gains, weights),
            )
            if k in extras:
                small, large = adjacent(current, extras[k][arm], STEPS[k])
                margins[str(k)][arm] = split_summary(
                    subtract(view(small, "long"), view(large, "long")), weights
                )
    for left in stops[:-1]:
        right = step
        key = f"{left}-{right}"
        changes[key] = {}
        families[key] = {}
        for arm in ARMS:
            old, new = panels[left][arm], panels[right][arm]
            changes[key][arm] = dict(
                nll_4k=split_summary(
                    subtract(view(old, "short"), view(new, "short")), weights
                ),
                nll_131k=split_summary(
                    subtract(view(old, "long"), view(new, "long")), weights
                ),
                gain=summarize(raw[right][arm] - raw[left][arm], weights)[0],
                revision=edits(old, new),
            )
        for name in ("F", "H"):
            families[key][name] = contrasts(
                raw[left][name + "1"],
                raw[left][name + "2"],
                raw[right][name + "1"],
                raw[right][name + "2"],
                weights,
            )
    return dict(levels=levels, changes=changes, families=families, adjacent=margins)
