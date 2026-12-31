"""Rebuild timing statistics and compare against a separate calculation in integer nanoseconds."""

from fractions import Fraction

from . import (
    ACCEPT,
    CONFIG,
    DESIGN,
    HERE,
    ORDERS,
    PREFIX,
    PROOF,
    READER,
    check,
    file_hash,
    read,
    summarize,
)

NAMES = ("prefill", "first", "first_including_prefill", "next63", "total")


def calculate(raw):
    a, b, c = raw
    return a, b, a + b, c, a + b + c


def center(values):
    a, b, c, d = sorted(values)
    return float((Fraction(b) + Fraction(c)) / 2)


def proof(data):
    trials = data["measured"]
    markers = data["observed"]
    result = data["report"]
    check(
        data["device"] == "cpu"
        and data["split"] == "synthetic"
        and [data[k] for k in ("batch", "seed", "threads")] == [1, 42, 1],
        "unregistered trial",
    )
    check(
        len(trials) == 4 and all(len(row) == 4 for row in trials),
        "missing or duplicate trial",
    )
    check(result == summarize(markers, trials), "stale metrics")
    check(set(result) == {"cpu", "wall"}, "missing clock")
    for clock in result:
        stats = result[clock]
        bank = {k: [] for k in CONFIG}
        for expected, row in zip(ORDERS, trials, strict=True):
            check(tuple(expected) == tuple(t["key"] for t in row), "changed order")
            for trial in row:
                k = trial["key"]
                check(
                    set(trial) == {"key", "cpu", "wall", "signature"}
                    and markers[k]["signature"] == trial["signature"],
                    "trial identity",
                )
                box = calculate(trial[clock])
                bank[k].append(dict(zip(NAMES, box, strict=True)))
        for k in CONFIG:
            check(
                markers[k]["active"] == ACCEPT and markers[k]["lexical"] == PREFIX,
                "different index horizon",
            )
            for name in NAMES:
                cell = stats["nanoseconds"][k][name]
                values = [b[name] for b in bank[k]]
                check(
                    cell
                    == dict(
                        median=center(values), minimum=min(values), maximum=max(values)
                    ),
                    "invalid clock statistic",
                )
        for label, cells in stats["pairs"].items():
            larger, smaller = label.split("_over_")
            for name in NAMES:
                ratios = [
                    Fraction(a[name], b[name])
                    for a, b in zip(bank[larger], bank[smaller], strict=True)
                ]
                ts = [float(x) for x in ratios]
                v = cells[name]
                check(
                    ts == v["values"]
                    and v["minimum"] == min(ts)
                    and v["maximum"] == max(ts)
                    and abs(v["median"] - center(ratios))
                    <= 1e-14 * max(1, v["median"]),
                    "invalid ratio",
                )
    return result


def checked():
    data = read(HERE / "trained-8954.json")
    ref = read(HERE.parent / "decoder_checks/trained-8954.json", PROOF)
    check(
        data["design"] == DESIGN == file_hash(HERE / "DESIGN.md")
        and data["code"] == file_hash(HERE / "__init__.py")
        and data["verification"] == PROOF
        and file_hash(HERE.parent / "decoder_checks/run.py") == READER
        and data["checkpoint"] == ref["checkpoint"]
        and ref["passed"],
        "wrong fixture or checkpoint",
    )
    check(
        all(file_hash(HERE.parent / k) == p for k, p in ref["frozen"].items()),
        "modified reader",
    )
    return proof(data)


def render(r):
    print("# Timing a single F2 request on generated IDs\n")
    print(
        "Each entry reports the median of four measured requests, in milliseconds. First includes one complete predict and append after prefill. The other 63 steps include both block commits. The median total is computed on entire requests.\n"
    )
    for clock, label in (("cpu", "Process CPU time"), ("wall", "Elapsed time")):
        print("## " + label + "\n")
        print(
            "| Setup | Neural prefix | Queries per block | Prefill | First | Prefill + first | Following 63 | Total |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, (width, rounds) in CONFIG.items():
            data = r[clock]["nanoseconds"][key]
            values = " | ".join(f'{data[k]["median"]/1e6:,.2f}' for k in NAMES)
            print(f"| {key} | {width:,} | {rounds} | {values} |")
        print(
            "\n| Paired total time ratio | Each of the four orders | Median |\n|---|---|---:|"
        )
        for pair, groups in r[clock]["pairs"].items():
            x = groups["total"]
            values = ", ".join(f"{t:.3f}" for t in x["values"])
            name = pair.replace("_over_", " / ")
            print(f"| {name} | {values} | {x['median']:.3f} |")
        if clock != "wall":
            print()


if __name__ == "__main__":
    render(checked())
