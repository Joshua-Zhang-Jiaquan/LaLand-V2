"""Rebuild the comparison from externally pinned JSON with Python -BS."""

import argparse
import hashlib
import json
from pathlib import Path

from restart_audit import check, digest
from . import PAIRS, POLICIES, STAGES, binding, summarize


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate JSON key")
    return result


def replay(path, pin):
    check(path.is_file() and not path.is_symlink(), "expected ordinary archive")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "wrong archive hash")
    data = json.loads(raw, object_pairs_hook=unique)
    check(
        type(data) is dict
        and set(data)
        == {"binding", "runtime", "warmup", "measured", "report", "receipt"},
        "archive schema",
    )
    body = {k: data[k] for k in ("binding", "runtime", "warmup", "measured")}
    check(digest(body) == data["receipt"], "stale timing receipt")
    meta = binding()
    check(digest(meta) == digest(data["binding"]), "implementation or workload drift")
    env = data["runtime"]
    check(
        type(env) is dict
        and set(env) == {"torch", "numpy", "python", "capability"}
        and all(type(v) is str and v.strip() for v in env.values()),
        "runtime metadata",
    )
    result = summarize(data["warmup"], data["measured"], meta["observed"]["signature"])
    check(digest(data["report"]) == digest(result), "stale estimates")
    return result


def render(report):
    print("# F2 CPU caching on the generated D request\n")
    print(
        "U disables caching, T enables native CPU autocast caching, and R retains eligible linear copies during emission. Each entry gives a median and the observed minimum to maximum across six triplets. Policy times are in milliseconds. The paired ratio T/R for the whole request is primary. Values above one favor R.\n"
    )
    for clock, label in (("cpu", "Process CPU"), ("wall", "Elapsed wall")):
        print("## " + label + "\n")
        print("| Stage | U | T | R | T/R | U/T | U/R |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, title in zip(
            STAGES,
            ("Prefill", "First", "Prefill + first", "Next 63", "Whole request"),
            strict=True,
        ):
            cell = report[clock][name]

            def show(row, scale):
                mid, lo, hi = (row[k] / scale for k in ("median", "minimum", "maximum"))
                return f"{mid:.3f} [{lo:.3f}, {hi:.3f}]"

            cols = [show(cell["nanoseconds"][key], 1e6) for key in POLICIES]
            cols.extend(show(cell["paired"][a + "_over_" + b], 1) for a, b in PAIRS)
            print("| " + " | ".join([title, *cols]) + " |")
        print()
    print(
        "The first step after prefill predicts an ID and appends the accepted ID. The next 63 include both commits and cache teardown. Native caching may warm during prefill while R pays for copies during emission. These ranges describe one host and input. They do not measure peak memory, production gains or accelerator speed."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    render(replay(args.archive, args.sha256))
