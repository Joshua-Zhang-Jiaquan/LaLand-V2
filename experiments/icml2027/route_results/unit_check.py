"""Supplement the sealed S17 review with whole-document margin checks.

No case outputs leave this process. The public execution total alone cannot
rule out offsetting changes between two documents.
"""

import sys

from . import direct, report


def expected(label, lexical, protected, flags, conditions):
    """Select the frozen parent anew before summing correctness by document."""
    if label == "linked":
        left, right = lexical["answers"], protected["answers"]
        n = 16
    else:
        report.need(
            label == "single" and len(set(conditions)) == len(conditions) == 6,
            "wrong single-key views",
        )
        left, right = ([data["scores"][k] for k in conditions] for data in (lexical, protected))
        n = 6
    report.need(len(left) == len(right) == len(flags) == n, "unpaired document")
    result = dict(documents=1, queries=n, accepted=0, joint_exact=0, joint_first=0)
    for a, b, flag in zip(left, right, flags, strict=True):
        report.need(type(flag.lookup) is bool, "nonbinary selection")
        result["accepted"] += int(flag.lookup)
        score = b["mixed"] if flag.lookup else a["native"]
        for k in ("exact", "first"):
            report.need(type(score[k]) is int and score[k] in (0, 1), "nonbinary outcome")
            result["joint_" + k] += score[k]
    return result


def verify(rows, execution):
    """Check each unit, reassemble additive counts and take maxima separately."""
    sums = {k: [] for k in ("linked", "single", "overall")}
    for label, row, ref in rows:
        report.need(label in ("linked", "single"), "unregistered panel")
        record = dict(row, units=1, passed=row["mismatched_queries"] == 0)
        direct._panel(record, ref, 1, 16 if label == "linked" else 6)
        sums[label].append(record)
        sums["overall"].append(record)
    for (label, data), n in zip(sums.items(), (32, 40, 72), strict=True):
        report.need(len(data) == n, "incomplete unit count")
        totals = {k: sum(entry[k] for entry in data) for k in direct._COUNTS}
        totals.update({k: max(entry[k] for entry in data) for k in direct._MAXIMA})
        totals.update(passed=all(row["passed"] for row in data))
        report.need(totals == execution[label], "aggregate differs from units")
    report.need(
        execution["passed"] is execution["overall"]["passed"]
        and execution["tolerance_nats"] == direct._TOLERANCE,
        "changed execution verdict",
    )


def checked(args, root, source, observer, native, protected):
    from content_reader.panel import CONDITIONS
    from route_switch import worker

    execution = worker.executed(args, root, source, observer, native, protected)
    records, _ = worker.p.open_packet(args.out, source, args.complete)
    flags = observer.generated()
    report.need(len(flags) == 752 and len(records) == 72, "wrong generation packet")
    rows = []
    offset = 0
    for i, rec in enumerate(records):
        label, j, width = ("linked", i, 16) if i < 32 else ("single", i - 32, 6)
        report.need(rec["unit"] == i and rec["label"] == label, "unexpected order")
        ref = expected(
            label, native[label][j], protected[label][j], flags[offset : offset + width], CONDITIONS
        )
        rows.append((label, rec["result"], ref))
        offset += width
    verify(rows, execution)
    print("verified paired margins and accounting in 72 units", flush=True)
    return execution


def main():
    from confirmation_training.binding import bind
    from route_switch import worker

    report.need(sys.argv[1:3] == ["review", "generation"], "generation review only")
    analyze = bind(worker.analyze, executed=checked)
    bind(worker.main, analyze=analyze)()


if __name__ == "__main__":
    main()
