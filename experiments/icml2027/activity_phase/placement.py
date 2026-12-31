"""Native whole-row placement, execution counts and observed per-board activity."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations, islice, permutations
import json
import math
from pathlib import Path
from statistics import fmean, median

from . import audit
from efficiency_v4.cost import CARDS, ROLES, STAGES, check

STAGE = STAGES[1]
START, WIDTH, BATCH = STAGE.start, STAGE.width, STAGE.batch
PIN = START + 119
PART = f"part-{START:05d}"
TYPES = ("PP", "PL", "LP", "LL")
CONTRASTS = {"one_vs_PP": ("PL LP", "PP"), "LL_vs_PP": ("LL", "PP"),
             "LP_vs_PL": ("LP", "PL")}


def verified(path, digest):
    content = path.read_bytes()
    check(hashlib.sha256(content).hexdigest() == digest, "metadata digest mismatch")
    return content


def lengths(raw):
    """Decode one metadata object at a time, retaining only the count of answer positions."""
    text = raw.decode("utf-8").strip()
    check(text.startswith("[") and text.endswith("]"), "invalid inventory")
    decoder = json.JSONDecoder()
    offset = 0
    counts = []
    for i in range(128 * BATCH):
        check(text[offset] == ("," if i else "["), "missing row separator")
        offset += 1
        while text[offset].isspace():
            offset += 1
        row, offset = decoder.raw_decode(text, offset)
        while text[offset].isspace():
            offset += 1
        prev = count = 0
        for a, b in row["answers"]:
            check(type(a) is type(b) is int and prev <= a < b <= WIDTH, "bad answer span")
            count += b - a
            prev = b
        check(bool(count) == (row["task"] != "plain"), "row kind mismatch")
        counts.append(count)
    check(offset == len(text) - 1, "excess rows")
    return counts


def pairs(counts):
    """Mirror training.objective.placements with packed=False and two serial rows."""
    check(len(counts) == BATCH and sum(bool(n) for n in counts) == 4, "unbalanced batch")
    return [(counts[r], counts[r + CARDS]) for r in range(CARDS)]


def pattern(pair):
    return "".join("L" if n else "P" for n in pair)


def layouts():
    """Exhaust all assignments of four linked rows to sixteen ordered positions."""
    counts = Counter()
    for linked in combinations(range(BATCH), 4):
        placed = pairs([int(i in linked) for i in range(BATCH)])
        counts[sum(pattern(p) == "PP" for p in placed)] += 1
    return dict(sorted(counts.items()))


def registered(root, pilot):
    """Trust the four existing training receipts, then verify the release and metadata."""
    folder = pilot / PART
    arms = {}
    for role in ROLES:
        key = "iterative-v4-" + role.lower() + "-s42"
        out = root / "results" / key
        pin = json.loads((out / f"step-{PIN:06d}.json").read_bytes())
        recipe, trace = pin["recipe"], pin["replays"]["1"]
        check((pin["step"], pin["world"], pin["seed"], recipe["id"], recipe["arm"],
               recipe["seed"], recipe["cycle"], trace["step"])
              == (PIN, CARDS, 42, key, role, 42, 4, START + 1), "wrong training receipt")
        if arms:
            check(pin["data"][PART] == digest, "inconsistent training release")
        digest = pin["data"][PART]
        execution = json.loads(verified(out / f"execution-{WIDTH}.json", trace["execution_sha256"]))
        arms[role] = (out, root / "ledger" / key, execution)
    release = json.loads(verified(folder / "release.json", digest))
    check((release["width"], release["count"]) == (WIDTH, BATCH * 128), "wrong release")
    counts = lengths(verified(folder / "rows.json", release["rows"]))
    return {START + i: pairs(counts[i * BATCH:(i + 1) * BATCH]) for i in range(128)}, arms


def trace_summary(execution, assignment, replay):
    """The execution sample precedes the measured profile and covers only PP, PL and LP."""
    e = execution
    check((e["step"], e["width"], e["world"], e["batch"], e["positions"], e["replay_seconds"])
          == (START + 1, WIDTH, CARDS, BATCH, WIDTH * BATCH, replay["seconds"]),
          "execution timing or shape mismatch")
    workers = e["workers"]
    check([w["rank"] for w in workers] == list(range(CARDS)), "unordered workers")
    flops = [w["matrix_flops"] for w in workers]
    check(all(type(f) is int and f > 0 for f in flops)
          and sum(flops) == e["total"]["matrix_flops"], "execution total mismatch")
    groups = {}
    for key in TYPES:
        indices = [j for j, pair in enumerate(assignment) if pattern(pair) == key]
        if indices:
            counts = [sum(assignment[j]) for j in indices]
            costs = [flops[j] for j in indices]
            groups[key] = dict(workers=len(indices), answer_positions=[min(counts), max(counts)],
                               matrix_flops=[min(costs), max(costs)])
    check({k: g["workers"] for k, g in groups.items()} == {"PP": 4, "PL": 2, "LP": 2},
          "unexpected execution placement")
    p, m = groups["PP"]["matrix_flops"], groups["PL"]["matrix_flops"]
    ordered = p[0] == p[1] > m[0] == m[1] and groups["LP"]["matrix_flops"] == m
    return dict(groups=groups, mixed_below_plain_with_equal_cost_by_count=ordered,
                max_over_mean_matrix_flops=max(flops) / fmean(flops))


def observe(out, ledger, schedule, execution):
    """Use exactly the strict eight-board snapshots in the original 65K audit."""
    with (out / "training.jsonl").open() as stream:
        rows = {r["step"]: r for r in map(json.loads, islice(stream, START - 1, PIN))}
    check(list(rows) == list(range(START, PIN + 1)), "incomplete credited updates")
    for i, row in rows.items():
        check(row["packed"] is None and row["batch"] == BATCH and row["width"] == WIDTH
              and sum(map(sum, schedule[i])) == row["answer_count"], "training layout mismatch")
    trace = trace_summary(execution, schedule[START + 1], rows[START + 1])
    events = {}
    with (out / "cost.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            i = e["step"]
            if e["event"] == "update" and i in rows and abs(e["hours"] - rows[i]["hours"]) < 1e-5:
                check(i not in events, "duplicate credited update")
                events[i] = e
                if i == PIN:
                    break
    check(events.keys() == rows.keys(), "incomplete cost receipts")
    profile = json.loads((out / f"profile-{WIDTH}.json").read_bytes())
    windows, _ = audit.windows(STAGE, rows, events, profile)
    steps = [i for i in rows if i >= START + 20 and "dev" not in rows[i]]
    check(steps == list(range(START + 20, PIN)), "different profile selection")
    streams = [list(audit._groups(p, windows[0].start, windows[-1].end))
               for p in sorted(ledger.glob("???/gpu.csv"))]
    samples, _ = audit.align(windows, streams)
    by_time = {g[0][0]: g for stream in streams for g in stream}
    check(all(samples), "missing per-update coverage")
    return trace, [(w, [by_time[s.first] for s in updates])
                   for w, updates in zip(windows, samples, strict=True)]


def centered(matrix):
    """Remove both the update mean and each board's persistent offset."""
    within = []
    for row in matrix:
        mean = fmean(row)
        within.append([v - mean for v in row])
    offsets = list(map(fmean, zip(*within, strict=True)))
    return [[v - offset for v, offset in zip(row, offsets, strict=True)] for row in within]


def association(tags, panels):
    """One linked-count predictor, equal updates, all fixed board permutations as a check."""
    x = centered([[t.count("L") for t in row] for row in tags])
    y = centered([list(map(fmean, zip(*panel, strict=True))) for panel in panels])
    check(len(x) == len(y), "panel mismatch")
    table = [[math.fsum(a * b for a, b in zip(col, target, strict=True))
              for target in zip(*y, strict=True)] for col in zip(*x, strict=True)]
    xx = math.fsum(v * v for row in x for v in row)
    yy = math.fsum(v * v for row in y for v in row)
    check(xx > 0 and yy > 0, "no identifying variation")
    # The count stays fixed within an update. Within-update fluctuations add
    # residual variation to snapshot-level estimates, leaving the slope unchanged.
    extra = 0.0
    for panel in panels:
        changes = []
        for row in panel:
            mean = fmean(row)
            changes.append([v - mean for v in row])
        for col in zip(*changes, strict=True):
            mean = fmean(col)
            extra += fmean((v - mean) ** 2 for v in col)
    rows = range(CARDS)
    xy = math.fsum(table[i][i] for i in rows)
    at_least = sum(math.fsum(table[i][j] for i, j in enumerate(order)) <= xy
                   for order in permutations(rows))
    return dict(per_linked_row=xy / xx, update_r2=xy ** 2 / (xx * yy),
                snapshot_r2=xy ** 2 / (xx * (yy + extra)),
                mappings_at_least_as_negative=at_least)


def difference(tags, values, case, control):
    def mean(group):
        selected = [v for t, v in zip(tags, values, strict=True) if t in group.split()]
        return fmean(selected) if selected else None

    a, b = mean(case), mean(control)
    return a - b if a is not None and b is not None else None


def measure(tags, samples, index):
    """Rank means, paired comparisons and a timing check by elapsed half."""
    panels, averages = [], []
    halves = [[], []]
    for labels, (w, groups) in zip(tags, samples, strict=True):
        panel = [[values[index] for _, values in g] for g in groups]
        panels.append(panel)
        averages.append(list(map(fmean, zip(*panel, strict=True))))
        mid = (w.start + w.end) / 2
        split = [[], []]
        for g, v in zip(groups, panel, strict=True):
            if g[-1][0] < mid:
                split[0].append(v)
            elif g[0][0] >= mid:
                split[1].append(v)
        for half, subset in enumerate(split):
            values = list(map(fmean, zip(*subset, strict=True)))
            halves[half].append(difference(labels, values, "LP", "PL") if subset else None)
    by_kind = {key: fmean(v for row, vs in zip(tags, averages, strict=True)
                           for t, v in zip(row, vs, strict=True) if t == key) for key in TYPES}
    comparisons = {name: audit._paired([difference(row, vs, case, control)
                                        for row, vs in zip(tags, averages, strict=True)])
                   for name, (case, control) in CONTRASTS.items()}
    return dict(rank_update_means=by_kind, paired=comparisons,
                LP_vs_PL_by_elapsed_half=list(map(audit._paired, halves)),
                linked_count_fit=association(tags, panels))


def report(root, pilot):
    schedule, arms = registered(root, pilot)
    tags = [list(map(pattern, schedule[i])) for i in range(START + 20, PIN)]
    counts = Counter(t for row in tags for t in row)
    load = Counter(row.count("LL") for row in tags)
    results = {}
    for role, (out, ledger, execution) in arms.items():
        receipt, samples = observe(out, ledger, schedule, execution)
        results[role] = dict(
            trace=receipt,
            snapshots=sum(len(g) for _, g in samples),
            median_seconds_by_LL_count={
                str(k): median(w.end - w.start for row, (w, _) in zip(tags, samples, strict=True)
                               if row.count("LL") == k) for k in sorted(load)
            },
            busy_pct=measure(tags, samples, 0), watts=measure(tags, samples, 1),
        )
    return dict(layouts_by_PP_count=layouts(),
                updates_per_arm=len(tags), rank_updates_per_arm=dict(counts),
                updates_by_LL_count=dict(load), fixed_permutations=math.factorial(CARDS),
                arms=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pilot", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = report(args.root, args.pilot)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError):
        parser.exit(2, "Placement telemetry failed validation.\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
