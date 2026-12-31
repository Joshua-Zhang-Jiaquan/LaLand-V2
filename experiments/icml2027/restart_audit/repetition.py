"""Read-only replay comparison for the first common receipt after step 9,728."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import (
    ARMS,
    BATCH,
    HERE,
    STEP,
    TOKENS,
    check,
    digest,
    file_hash,
    history,
    read,
    stream,
    summary,
    validate_update,
)
from .cause import REPORT

END = STEP + 128
FIELDS = ("denoise", "answers", "router", "state_loss", "objective", "grad")
IDENTICAL = (
    "step",
    "stage",
    "tokens",
    "width",
    "batch",
    "answer_count",
    "packed",
    "lr",
)


def probes(obj, latest):
    """Check the trainer's independently restored samples on all eight ranks."""
    check(
        obj["checkpoint"] == latest
        and obj["world"] == 8
        and obj["bucket_cap_mb"] == 64
        and obj["discarded_positions"] == obj["credited_positions"] == 2 * BATCH
        and [x["step"] for x in obj["updates"]] == [STEP + 1, STEP + 2]
        and all(len(x["checks"]) == 8 for x in obj["updates"]),
        "partial or unrelated restart probes",
    )
    rows = [r for x in obj["updates"] for r in x["checks"]]
    for r in rows:
        diffs = r["loss_differences"]
        check(
            set(diffs) == set(FIELDS)
            and r["values"] == 11523
            and all(0 <= x < math.inf for x in (r["max_abs"], *diffs.values()))
            and r["exact"] is (r["max_abs"] == 0 and not any(diffs.values())),
            "invalid restart diagnostic",
        )
    return dict(
        rank_updates=len(rows),
        exact_rank_updates=sum(x["exact"] for x in rows),
        values_per_rank_update=rows[0]["values"],
        max_abs_sample=max(x["max_abs"] for x in rows),
        max_abs_scalar={k: max(x["loss_differences"][k] for x in rows) for k in FIELDS},
        disposable_positions=obj["discarded_positions"],
    )


def differences(old, new):
    check(0 < len(old) <= len(new) and set(old) <= set(new), "incomplete repeat")
    for step, r in old.items():
        s = new[step]
        check(
            all(r[k] == s[k] for k in IDENTICAL)
            and all(math.isfinite(x[k]) for x in (r, s) for k in FIELDS),
            "changed learning rate, cursor, denominator or nonfinite scalar",
        )
    out = {}
    for field in FIELDS:
        pairs = [(r[field], new[step][field]) for step, r in old.items()]
        delta = [abs(y - x) for x, y in pairs]
        out[field] = dict(
            equal=sum(x == 0 for x in delta),
            max_abs=max(delta),
            mean_abs=math.fsum(delta) / len(delta),
            outside_scalar_tolerance=sum(
                not math.isclose(x, y, rel_tol=0.002, abs_tol=1e-5) for x, y in pairs
            ),
        )
    return out


def saved_prefix(folder, public):
    prefix = hashlib.sha256()
    rows = {}
    for i, (line, r) in enumerate(stream(folder / "training.jsonl"), 1):
        check(r["step"] == i, "unexpected training row")
        if i <= STEP:
            prefix.update(line)
        else:
            validate_update(i, r)
            rows[i] = r
        if i == END:
            break
    check(
        len(rows) == 128 and prefix.hexdigest() == public["prefix"],
        "missing or changed retained prefix",
    )
    return rows


def clock(old_dir, folder, rows):
    """Allow duplicate step numbers in the cost log only with unambiguous attempts."""
    before = old_dir / "cost.jsonl"
    last = None
    continued = []
    prefix = hashlib.sha256()
    size = 0
    total = before.stat().st_size
    for line, event in stream(folder / "cost.jsonl"):
        if size < total:
            prefix.update(line)
            size += len(line)
            last = event
            continue
        continued.append(event)
        if event["event"] == "checkpoint" and event["step"] == END:
            break
    check(
        size == total
        and prefix.hexdigest() == file_hash(before)
        and last is not None
        and continued
        and continued[-1]["event"] == "checkpoint"
        and continued[-1]["step"] == END,
        "missing interrupted cost history or later checkpoint",
    )
    prior = last["hours"]
    for event in continued:
        check(
            prior < event["hours"] < math.inf and event["attempt"] != last["attempt"],
            "nonmonotone or repeated billing identity",
        )
        prior = event["hours"]
    updates = [e for e in continued if e["event"] == "update"]
    for i, r in rows.items():
        hits = [
            e for e in updates if e["step"] == i and abs(e["hours"] - r["hours"]) < 1e-5
        ]
        check(len(hits) == 1, "ambiguous charged update")
    return dict(
        attempts=len({e["attempt"] for e in continued}),
        added_updates=len(updates),
        retained_updates=len(rows),
        credited_optimizer_h=math.fsum(r["seconds"] for r in rows.values()) / 450,
        trainer_increment_h=continued[-1]["hours"] - last["hours"],
        history=digest(continued),
    )


def one(arm, old_dir, folder, public, receipt):
    _, _, abandoned = history(old_dir)
    del abandoned[STEP]
    rows = saved_prefix(folder, public)
    restart = read(folder / f"restart-{STEP}.json")
    proof = probes(restart, read(old_dir / "latest.json"))
    m = read(folder / f"step-{END:06d}.json")
    before = read(old_dir / f"step-{STEP:06d}.json")
    dev = read(folder / f"dev-{END}.json")
    check(
        m["recipe"]["arm"] == arm
        and m["step"] == END
        and m["tokens"] == TOKENS + 128 * BATCH
        and not m.get("blocked")
        and all(
            m[k] == before[k]
            for k in (
                "recipe",
                "source",
                "release_sha256",
                "seed",
                "world",
                "config",
                "inventory",
                "long_dev",
                "replays",
            )
        )
        and m["sha256"] == receipt["checkpoint"]
        and m["hours"] == receipt["hours"] == rows[END]["hours"]
        and digest([rows[END], m, dev]) == receipt["evidence"]
        and dev["split"] == "development"
        and rows[END]["dev"] == dev["causal"],
        "incompatible resumed checkpoint",
    )
    return dict(
        replay_digest=digest(restart),
        probes=proof,
        cost=clock(old_dir, folder, rows),
        repeated_updates=len(abandoned),
        repeated_positions=len(abandoned) * BATCH,
        metrics=differences(abandoned, rows),
    )


def run(private, root, report, pin):
    previous = read(HERE / "stopped.json", REPORT)
    check(summary(private) == previous, "original capture changed")
    observed = read(report, pin)
    check(
        observed["step"] == END
        and observed["positions"] == TOKENS + 128 * BATCH
        and set(observed["readers"]) == set(ARMS),
        "wrong matched checkpoint",
    )
    result = {}
    for arm in ARMS:
        rid = "iterative-v4-" + arm.lower() + "-s42"
        result[arm] = one(
            arm,
            private / rid,
            root / "results" / rid,
            previous["reader"][arm],
            observed["readers"][arm],
        )
    check(
        sum(r["repeated_positions"] for r in result.values())
        == previous["totals"]["unsaved_positions"],
        "missed abandoned positions",
    )
    return dict(
        version="repeat-after-interruption-v1",
        from_step=STEP,
        through=END,
        original=REPORT,
        new=pin,
        implementation=file_hash(Path(__file__)),
        per_reader=128 * BATCH,
        readers=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "private", "report"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pin", required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
