"""Synthetic all-row census. Never visit a corpus, split or checkpoint."""

from collections import Counter
from itertools import combinations

from data import check
from .plan import BASE, STRIDE, STEPS, PARTS, PHASES, Schedule, guard, receipt


def _descriptor(row, width):
    """Unique physical identity plus synthetic domain, task and evidence addresses."""
    domain = (row * 19 + row // 17) % 4
    task = 0 if row % 4 else 1 + ((row // 4) % 4)
    # Addresses are relative to the unaltered row, including the short alignment row.
    pages = (
        (row % (width // 32 - 2),)
        if task == 1
        else ((0, 1 + row % (width // 32 - 2)) if task else ())
    )
    return domain, task, pages


def census():
    guard()
    plans = [Schedule(phase, label) for phase, labels in PHASES.items() for label in labels]
    # One byte per available key in a bounded space, never per token or noise scalar.
    used = bytearray(16 * STRIDE)
    seen = [bytearray(329776) for _ in plans]
    domains = Counter()
    tasks = Counter()
    counts = Counter()
    differing = {pair: Counter() for pair in combinations(range(len(plans)), 2)}

    def reserve(key):
        check(BASE <= key < BASE + len(used) and not used[key - BASE], "overlapping key")
        used[key - BASE] = 1

    for plan in plans:
        reserve(plan.root("initialization"))
    for start, width, batch, n in PARTS:
        parts = [plan.bundle(start) for plan in plans]
        check(
            len({part.bytes() for part in parts}) == len(plans), "identical release permutation"
        )
        rows = counts["rows"]
        descriptors = [_descriptor(rows + i, width) for i in range(batch * n)]
        for k, (plan, part) in enumerate(zip(plans, parts, strict=True)):
            reserve(plan.root("permutation") + start)
            check(part == Schedule(plan.phase, plan.label).bundle(start), "pair replay mismatch")
            for local in range(n):
                step = start + local
                ordered = part.indices[local * batch : (local + 1) * batch]
                first = ordered[0] // batch * batch
                check(
                    sorted(ordered) == list(range(first, first + batch))
                    and sum(bool(descriptors[j][1]) for j in ordered) == batch // 4,
                    "mixed parent domain, task or page inventory",
                )
                for j, original in enumerate(ordered):
                    seen[k][rows + original] += 1
                    reserve(plan.row_key("corruption", step, j))
                    reserve(plan.row_key("latent", step, j))
        for pair, value in differing.items():
            a, b = (parts[k].indices for k in pair)
            value["moved_rows"] += sum(u != v for u, v in zip(a, b, strict=True))
            value["moved_updates"] += sum(
                u // batch != v // batch for u, v in zip(a[::batch], b[::batch], strict=True)
            )
        for domain, task, pages in descriptors:
            domains[domain] += 1
            tasks[task] += 1
            counts["synthetic_evidence_pages"] += len(pages)
        counts.update(rows=batch * n, positions=batch * width * n, updates=n, releases=1)
    check(
        all(a.count(1) == 329776 for a in seen)
        and tasks[0] == 247332
        and counts["positions"] == 10**10
        and counts["updates"] == 11778,
        "lost or repeated physical entries",
    )
    check(42 + 64 * len(STEPS) + 31 < BASE, "overlap with historical names")
    receipts = [receipt(plan) for plan in plans]
    check(len({x["order"] for x in receipts}) == 4, "same actual order")
    old = lambda distance: sum(b - distance for _, _, b in STEPS)
    return dict(
        synthetic_only=True,
        per_run=dict(
            **counts,
            plain=tasks[0],
            linked=counts["rows"] - tasks[0],
            generated_domains=dict(domains),
            generated_tasks=dict(tasks),
        ),
        old_shared_row_keys={"42-43": old(1), "43-44": old(1), "42-44": old(2)},
        isolated_keys=used.count(1),
        shared_between_logical_seeds=0,
        differences={
            f"{plans[i].label}-{plans[j].label}": dict(row) for (i, j), row in differing.items()
        },
        receipts=receipts,
    )
