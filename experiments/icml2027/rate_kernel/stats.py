"""Exactly eight histories, two request shapes, three paths and six paired orders."""

from statistics import median

from short_report_262 import require

from .measure import HISTORIES, PATHS, REPEATS, SHAPES, schedule

CLOCKS = ("cpu", "wall")


def _item(m, path, idx, repeat):
    samples = [trial[path][idx] for trial in m]
    require(all(type(x) is int and 0 < x < 10**12 for x in samples), "invalid clock value")
    return median(samples)/(repeat*1.e6)


def _ratios(x, target):
    ratios = [row["Compiled"]/row[target] for row in x]
    return dict(median=median(ratios), minimum=min(ratios), maximum=max(ratios),
                faster=sum(t < 1. for t in ratios))


def decisions(a):
    def qualifies(k):
        r = a[k]["cpu"]["ratios"]
        return r["Python"]["median"] < 1. and r["Q"]["median"] <= 1.30
    ok = {k: qualifies(k) for k in SHAPES}
    return dict(ok, advance=all(ok.values()))


def summarize(records):
    require(type(records) is dict and tuple(records) == HISTORIES and
            all(type(i) is int and tuple(v) == SHAPES for i, v in records.items()),
            "wrong timing roster")
    out = {}
    for k in SHAPES:
        for i, r in records.items():
            group = r[k]
            require(type(group) is list and [tuple(row) for row in group] == list(schedule(i, k))
                    and all(len(row[p]) == 2 for row in group for p in PATHS),
                    "unbalanced schedule")
        out[k] = {}
        for idx, clock in enumerate(CLOCKS):
            times = [{p: _item(r[k], p, idx, REPEATS[k]) for p in PATHS}
                     for r in records.values()]
            out[k][clock] = dict(milliseconds={p: median(u[p] for u in times) for p in PATHS},
                                 ratios={p: _ratios(times, p) for p in PATHS[:2]})
    return dict(clocks=out, decisions=decisions(out), histories=len(records),
                repeats=dict(REPEATS), orders=6)


def render(result):
    x = result["clocks"]
    require(decisions(x) == result["decisions"] and result["histories"] == 8
            and result["repeats"] == REPEATS and result["orders"] == 6,
            "wrong timing decisions")
    lines = ["# Earlier-key score times", "",
             "Each cell in milliseconds is the median across eight history medians. "
             "Ratios divide the compiled time by the comparator within history first. "
             "Lower is faster. A batch produces 258 rows. Single produces one.", "",
             "| Shape | Clock | Q ms | Python ms | Compiled ms | Compiled / Q | Compiled / Python |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for kind in SHAPES:
        for k in CLOCKS:
            row = x[kind][k]
            elapsed = [f'{row["milliseconds"][p]:.6f}' for p in PATHS]
            ratios = []
            for ref in PATHS[:2]:
                m = row["ratios"][ref]
                ratios.append(f'{m["median"]:.4f} [{m["minimum"]:.4f}, {m["maximum"]:.4f}] '
                              f'({m["faster"]}/8)')
            lines.append("| " + " | ".join([kind, k, *elapsed, *ratios]) + " |")
    lines.extend(["", "Brackets show the minimum and maximum ratios. Counts give strict wins. "
                  "The CPU rule needs a median below one against Python and at most 1.30 against "
                  "warm dense Q on both shapes. Wall time is descriptive. "
                  "The comparison excludes other inference work and writes.", ""])
    return "\n".join(lines)
