"""Offline inventory, execution profile and matched checkpoint verification.

Never issue a launch or open a held-out dataset. Print aggregates and run IDs only.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from data import TOKENIZER, TOTAL, Bundle, bundle_path, bundles, check, read, sha

from . import execution
from .config import INVENTORY, LINKS, LONG_DEV, STARTS, STEPS, releases
from .objective import Batch
from .qualification import prefer, summarize
from .targets import evidence, screen_tags


def verify_binding(task, x, a, b, selected, positions, tokenizer, math_suffix):
    """Reconstruct an answer from only the pages that receive evidence supervision."""
    check(len(selected) == (2 if task in ("related", "math") else 1), "required page count")
    key = selected[0]
    query_end = a - math_suffix if task == "math" else a
    check(np.array_equal(x[query_end - 8 : query_end], x[key : key + 8]), "incorrect query key")
    latest = selected[-1]
    if task == "related":
        check(
            np.array_equal(x[key + 8 : key + 16], x[latest : latest + 8]),
            "incorrect intermediate key",
        )
    if task == "update":
        old = positions[0]
        check(
            old < latest
            and np.array_equal(x[old : old + 8], x[latest : latest + 8])
            and not np.array_equal(x[old + 8 : old + 12], x[a:b]),
            "obsolete update selected",
        )
    if task == "math":
        check(np.array_equal(x[key : key + 8], x[latest : latest + 8]), "operand keys differ")
        operands = []
        for symbol, pos in zip(("x", "y"), selected, strict=True):
            value = tokenizer.decode(x[pos + 8 : pos + 16].tolist())
            operand = re.match(rf" {symbol}=(\d+)\n", value)
            check(operand is not None, "operand outside exact page")
            operands.append(int(operand[1]))
        check(sum(operands) == int(tokenizer.decode(x[a:b].tolist())), "wrong sum")
    else:
        check(np.array_equal(x[a:b], x[latest + 8 : latest + 12]), "wrong answer")


def bindings(tokens, rows, labels, tags, tokenizer, math_suffix):
    counts = Counter()
    for i, row in enumerate(rows):
        if row["task"] == "plain":
            continue
        links = tags[row["slot"]]["links"] if "slot" in row else row["annotations"]
        for (a, b), ann in zip(row["answers"], links, strict=True):
            selected = [16 * p for p in labels[i, a // 32].tolist() if p >= 0]
            verify_binding(
                row["task"], tokens[i], a, b, selected, ann["evidence"], tokenizer, math_suffix
            )
            counts[row["task"]] += 1
    return counts


def inventory(root, payload=False, binding_scope=None):
    commitments = releases(root)
    tags = screen_tags(root)
    reports = {}
    checked = Counter()
    if binding_scope:
        from tokenizers import Tokenizer

        path = root.parent / "hl-next16/raw/tokenizer.json"
        check(sha(path) == TOKENIZER, "unknown tokenizer")
        tokenizer = Tokenizer.from_file(str(path))
        suffix = len(tokenizer.encode(" =", add_special_tokens=False).ids)
    for start, width, b, count in bundles():
        path = bundle_path(root, start)
        info = read(path / "release.json")
        check(
            sha(path / "release.json") == commitments[path.name]
            and info["tokenizer"] == TOKENIZER
            and info["width"] == width
            and info["count"] == count * b
            and sha(path / "rows.json") == info["rows"],
            "changed release",
        )
        inspect = binding_scope == "all" or (binding_scope == "screen" and start == 1)
        data = Bundle(path) if payload or inspect else None
        rows = data.rows if data is not None else read(path / "rows.json")
        check(len(rows) == b * count, "wrong bundle size")
        result = reports[str(start)] = dict(
            width=width, positions=b * count * width, rows=len(rows), answers=0, pages=0
        )
        for j in range(0, len(rows), b):
            portion = rows[j : j + b]
            batch = Batch.from_rows(portion, width)
            labels = evidence(portion, width, tags)
            if inspect:
                checked.update(
                    bindings(data.x[j : j + b], portion, labels, tags, tokenizer, suffix)
                )
            result["answers"] += batch.labels
            result["pages"] += int((labels >= 0).sum())
        if start == 1:
            check({r["slot"] for r in rows if r["answers"]} == tags.keys(), "screen coverage")
    totals = {
        k: sum(d[k] for d in reports.values()) for k in ("rows", "positions", "answers", "pages")
    }
    check(totals["positions"] == TOTAL and len(reports) == len(commitments), "incomplete schedule")
    return dict(
        inventory=INVENTORY,
        links=LINKS,
        full_payload_digests=payload or binding_scope == "all",
        binding_scope=binding_scope,
        verified_bindings=dict(checked),
        bundles=len(reports),
        screen=reports["1"],
        **totals,
    )


def metadata(out):
    run = read(out / "run.json")
    check(
        run["inventory"] == INVENTORY and run["long_dev"] == LONG_DEV and run["world"] == 8,
        "unrecognized training release",
    )
    return run


def profiles(paths, width):
    stages = {STEPS[first - 1][1]: stage for stage, first in enumerate(STARTS)}
    check(width in stages, "unsupported stage")
    stage = stages[width]
    first = STARTS[stage]
    group = None
    records = []
    for out in paths:
        run = metadata(out)
        stable = run.copy()
        stable.pop("requested")
        recipe = run["recipe"].copy()
        for key in ("id", "policy", "stream"):
            recipe.pop(key)
        stable["recipe"] = recipe
        if group is None:
            group = stable
        check(group == stable, "different experiment")
        replay = read(out / f"replay-{width}.json")
        check(
            replay["step"] == first + 1
            and len(replay["checks"]) == run["world"]
            and all(r["values"] > 0 and math.isfinite(r["max_abs"]) for r in replay["checks"]),
            "missing replay",
        )
        check(read(out / "latest.json")["step"] >= first + 119, "profile not yet committed")
        with (out / "training.jsonl").open() as f:
            rows = [json.loads(line) for i, line in enumerate(f, 1) if first <= i < first + 120]
        r = summarize(rows, stage)
        check(read(out / f"profile-{width}.json") == r, "profile mismatch")
        if "execution_sha256" in replay:
            meter = out / f"execution-{width}.json"
            check(sha(meter) == replay["execution_sha256"], "execution digest")
            work = read(meter)
            expected = execution.rates(work, r)
            check(read(out / f"cost-profile-{width}.json") == expected, "execution rates")
            r["cost"] = expected
        records.append(
            dict(
                **r,
                id=run["recipe"]["id"],
                policy=run["recipe"]["policy"] if stage == 0 else None,
                stream=run["recipe"]["stream"].get(str(width), [4096, 16]),
            )
        )
    winner = prefer(records)
    return dict(width=width, profiles=records, preferred=winner["id"])


def receipt(out, step):
    check(type(step) is int and 1 <= step <= len(STEPS), "bad step")
    path = out / f"step-{step:06d}.pt"
    meta = read(path.with_suffix(".json"))
    check(meta["step"] == step and sha(path) == meta["sha256"], "checkpoint digest")
    check(meta["tokens"] == sum(n * b for _, n, b in STEPS[:step]), "token cursor")
    return meta


def match(paths, hours, tolerance):
    """Report predeclared crossings without using any score to choose checkpoints."""
    check(
        len(paths) >= 2 and math.isfinite(hours) and hours > 0 and 0 <= tolerance < 1,
        "invalid comparison",
    )
    rows = []
    reference = None
    for out in paths:
        run = metadata(out)
        current = read(out / "latest.json")
        pointer = receipt(out, current["step"])
        check(
            pointer["sha256"] == current["sha256"]
            and all(
                pointer[k] == run[k]
                for k in ("recipe", "seed", "world", "source", "inventory", "long_dev")
            ),
            "wrong latest checkpoint",
        )
        crossing = [s for h, s in pointer["cost_steps"].items() if float(h) == hours]
        check(len(crossing) == 1 and crossing[0] <= current["step"], "missing predeclared crossing")
        step = crossing[0]
        meta = pointer if step == current["step"] else receipt(out, step)
        check(
            all(
                meta[k] == pointer[k]
                for k in (
                    "recipe",
                    "config",
                    "source",
                    "inventory",
                    "screen",
                    "long_dev",
                    "seed",
                    "world",
                )
            ),
            "wrong run",
        )
        stage = STEPS[step - 1][0]
        release = run.get("release_sha256")
        check(
            release == pointer.get("release_sha256") == meta.get("release_sha256"),
            "release mismatch",
        )
        if release:
            check(re.fullmatch("[a-f0-9]{64}", release), "archive digest")
        paired = (stage, run["seed"], run["world"], release or run["source"], run["screen"])
        if reference is None:
            reference = paired
        check(paired == reference, "different stage, seed, release or trainer")
        h = meta["hours"]
        check(math.isfinite(h) and h >= hours, "cost cursor")
        rows.append(
            dict(
                id=run["recipe"]["id"],
                step=step,
                stage=stage,
                positions=meta["tokens"],
                hours=h,
                sha256=meta["sha256"],
            )
        )
    check(len(set(r["id"] for r in rows)) == len(rows), "duplicate run")
    drift = max(r["hours"] for r in rows) / hours - 1
    return dict(
        requested_trainer_hours=hours,
        within_tolerance=drift <= tolerance,
        max_relative_overshoot=drift,
        tolerance=tolerance,
        checkpoints=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="op", required=True)
    inv = commands.add_parser("inventory")
    inv.add_argument("--data", type=Path, required=True)
    inv.add_argument("--payload", action="store_true")
    inv.add_argument("--bindings", choices=["screen", "all"])
    prof = commands.add_parser("profiles")
    prof.add_argument("--width", type=int, required=True)
    prof.add_argument("runs", nargs="+", type=Path)
    pair = commands.add_parser("match")
    pair.add_argument("--hours", type=float, required=True)
    pair.add_argument("--tolerance", type=float, required=True)
    pair.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.op == "inventory":
        result = inventory(args.data, args.payload, args.bindings)
    elif args.op == "profiles":
        result = profiles(args.runs, args.width)
    else:
        result = match(args.runs, args.hours, args.tolerance)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
