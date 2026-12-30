"""Close an already verified D history against actual per-update matrix counts.

The terminal receipt commits the exact training byte stream, including both
copied prefixes. No estimate from a representative update enters these sums.
"""

from hashlib import sha256
from math import isfinite

from confirmation import stages
from confirmation_training import gates, runtime
from data import check, sha
from finalist_dev.records import _json
from long_training import contract as c
from staged_training import evidence
from training import config, execution

from .matrix_meter import WORLD, VERSION, valid


def _read(path):
    check(path.is_file() and path.resolve() == path, "missing or indirect work artifact")
    return _json(path.read_bytes())


def _sample(home, stage, record):
    w = stage.width
    path = home / f"execution-{w}.json"
    report = _read(path)
    check(
        _read(home / f"replay-{w}.json") == record
        and sha(path) == record["execution_sha256"]
        and report["version"] == execution.VERSION
        and report["world"] == WORLD == len(report["workers"])
        and report["step"] == stage.replay == record["step"]
        and report["width"] == w
        and report["batch"] == config.STEPS[stage.replay - 1][2]
        and report["positions"] == w * report["batch"]
        and execution.reduce_ops([dict(ops=report["operators"])])["total"] == report["total"],
        "changed sampled report",
    )
    ranks = []
    for i, worker in enumerate(report["workers"]):
        check(
            type(worker["rank"]) is int and worker["rank"] == i and valid(worker["matrix_flops"]),
            "changed sample rank",
        )
        ranks.append(worker["matrix_flops"])
    check(sum(ranks) == report["total"]["matrix_flops"], "sample total drift")
    return ranks


def _increment(item, expected):
    check(
        type(item) is dict
        and set(item) == {"version", "retained", "sampled"}
        and item["version"] == VERSION
        and type(item["retained"]) is list
        and len(item["retained"]) == WORLD
        and all(map(valid, item["retained"]))
        and item["sampled"] == expected
        and all(map(valid, item["sampled"])),
        "missing or altered rank work",
    )
    return sum(item["retained"]), sum(expected)


def _sum(lines, addresses, samples, ends, step, positions):
    """One ordered pass, checking row identities, both clocks and every prefix."""
    total = 0
    matched = None
    clock = 0
    token_count = 0
    retained, sampled = 0, 0
    stream = sha256()
    stages_done = []
    for i, (line, address, shape) in enumerate(zip(lines, addresses, config.STEPS, strict=True), 1):
        row = _json(line)
        stage, width, batch = shape
        token_count += width * batch
        check(
            line.endswith(b"\n")
            and all(type(row[k]) is int for k in ("step", "stage", "width", "batch", "tokens"))
            and (row["step"], row["stage"], row["width"], row["batch"], row["tokens"])
            == (i, stage, width, batch, token_count)
            and row["input_sha256"] == address
            and type(row["hours"]) in (int, float)
            and isfinite(row["hours"])
            and row["hours"] > clock,
            "changed training coordinates or clock",
        )
        stream.update(line)
        clock = row["hours"]
        if i in samples:
            check(address == samples[i][0], "sample address drift")
        actual, repeated = _increment(row["matrix_work"], samples[i][1] if i in samples else [])
        retained += actual
        sampled += repeated
        total += actual + repeated
        if i == step:
            matched = dict(step=i, hours=clock, positions=token_count, matrix_flops=total)
        if i in ends:
            check(stream.hexdigest() == ends[i] and sampled > 0, "changed stage prefix")
            stages_done.append(
                dict(
                    stage=stage,
                    step=i,
                    positions=token_count,
                    hours=clock,
                    training_sha256=ends[i],
                    retained=retained,
                    sampled=sampled,
                )
            )
            retained = sampled = 0
    check(
        matched
        and stage + 1 == len(stages_done) == len(ends) == len(samples)
        and not retained
        and not sampled
        and token_count == positions
        and sum(x["retained"] + x["sampled"] for x in stages_done) == total,
        "incomplete work history",
    )
    return total, matched, stages_done


def reviewed(paths, run, crossing_step):
    """Call after paired_closure.history has replayed the grant and terminal boundary."""
    last = config.ENDS[-1]
    check(type(crossing_step) is int and 0 < crossing_step <= last, "unknown cost point")
    out = paths.home(4)
    final = _read(out / f"step-{last:06d}.json")
    run.check_meta(final)
    check(
        final["step"] == last
        and final["tokens"] == 10**10
        and set(final["replays"]) == {str(i) for i in range(5)},
        "wrong final checkpoint",
    )
    inherited = _read(out / "plan-131072.json")["origin"]["inherited_gpu_hours"]
    samples, ends = {}, {}
    for i, width in enumerate(stages.CAPS):
        stage = gates.Stage(width)
        home = paths.home(i)
        record = final["replays"][str(i)]
        samples[stage.replay] = record["input_sha256"], _sample(home, stage, record)
        if i < 2:
            ends[stage.last] = sha(home / "training.jsonl")
            continue
        boundary = _read(home / f"boundary-{width}.json")
        meta = _read(home / f"step-{stage.last:06d}.json")
        run.check_meta(meta)
        trace = evidence.ledger(home, stage.last, meta["sha256"], inherited)
        check(
            boundary["passed"] is True
            and boundary["ledger"] == trace
            and trace["checkpoint_hours"] == meta["hours"],
            "wrong stage boundary",
        )
        ends[stage.last] = trace["training_sha256"]
    with (out / "training.jsonl").open("rb") as fp:
        total, point, parts = _sum(
            fp, runtime.history(run.schedule, last), samples, ends, crossing_step, 10**10
        )
    home = paths.home(config.STEPS[crossing_step - 1][0])
    crossed = _read(home / f"step-{crossing_step:06d}.json")
    run.check_meta(crossed)
    check(
        crossed["step"] == crossing_step
        and crossed["tokens"] == point["positions"]
        and crossed["hours"] == point["hours"]
        and final["hours"] == parts[-1]["hours"],
        "cost checkpoint differs from training record",
    )
    proof = dict(
        version=VERSION,
        world=WORLD,
        run_sha256=c.digest(run.binding),
        crossing=point,
        stages=parts,
        final=total,
        replays_sha256=c.digest(final["replays"]),
    )
    return dict(
        cost_trace=c.digest(proof), final=total, crossing=point["matrix_flops"], proof=proof
    )
