"""Read-only, case-free cycle-four checks of a single completed long allocation."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median

# Frozen worker, approval, and source pins from restart_audit/admission.py and
# stream_c4/optimizer_plan.json. The caller authenticates the allocation ticket.
COMMIT = "b457a518c53ae94f348bb982093d28309fcd2ef0ed5f713af8e93ba999b1a92d"
RELEASE = "a83bfd5fa60e089a9cf93d0e2c6e603ce17e65c9bc1799eefdde99615ed420cd"
SOURCE = "2cf85a50c0eb0eb5c6977cd177d3eef297823326a5e128c2a089e736453c4b3f"
BILLING = "d138e8ed58cb65041558f2c714a587c35dbe06053ec686e9d5f4da554dde598f"
INVENTORY = "bf70033b4fef221b14537149dc092c686fe650ccf1ccb6ab592c8001d003486e"
SCREEN = "2c98e65cd02fa7174fc21e00255d01bc30a4d43f99651aaffca6d3c1df68abf1"
LONG_DEV = "48e2eef6d7a2ee5e257f5d14064535de99a4c039ae50f07c92a72bc409c75fbb"
ENDS = (8834, 10882, 11394, 11650, 11778)
STOPS = (10882, 11002, 11394, 11514, 11650, 11770, 11778)
PINS = sorted({120, 128, 2048, 4096, 6144, 8834, 8954, *STOPS})
LOSSES = {"objective", "grad", "denoise", "answers", "router", "state_loss"}
COUNTERS = {
    "calls",
    "matrix_flops",
    "scalar_flops_estimate",
    "nonlinear_calls",
    "unmodeled_float_outputs",
    "fused_attention_rectangle_flops",
    "fused_causal_savings_estimate",
}
PHASES = {"inputs", "forward", "backward", "backward_grad_enabled", "clip", "optimizer"}
PARAMS = 200_693_283
TRAINABLE = 200_526_883
WORLD = 8
VERSION = "icml2027-execution-v2"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _same(a, b):
    # Python's == conflates booleans with 0 and 1.
    return _digest(a) == _digest(b)


def _unique(items):
    result = dict(items)
    _check(len(items) == len(result), "duplicate JSON field")
    return result


def _parse(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def _finite(value):
    number = float(value)
    _check(math.isfinite(number), "nonfinite receipt")
    return number


def _file(out, name):
    path = out / name
    _check(path.is_file() and not path.is_symlink(), "missing or redirected " + name)
    return path


def _read(out, name):
    return _parse(_file(out, name + ".json").read_bytes())


def _lines(out, name):
    with _file(out, name + ".jsonl").open("rb") as stream:
        for line in stream:
            _check(line.endswith(b"\n"), "unfinished log record")
            yield _parse(line)


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _geometry(start, stop):
    _check(
        type(start) is type(stop) is int and (start, stop) in zip(STOPS, STOPS[1:]),
        "expected adjacent registered stops from 10882",
    )
    stage = next(i for i, end in enumerate(ENDS) if stop <= end)
    first = ENDS[stage - 1] + 1
    width = 1 << (15 + stage)
    _check(stop in (first + 119, ENDS[stage]), "unexpected width schedule")
    # The alignment update contributes 15,936 x 16. Each stage after 65K adds 2^30.
    origin = 8833 * 16384 * 32 + 15936 * 16 + 2048 * 65536 * 16 + (stage - 2) * 2**30
    return stage, first, width, origin


def _identity(out, arm, stop, ticket):
    rid = f"iterative-v4-{arm.lower()}-s42"
    run = _read(out, "run")
    recipe, config = run["recipe"], run["config"]
    minutes = ticket["minutes"][rid]
    _check(
        out.name == rid
        and out.is_dir()
        and ticket["version"] == "iterative-v4"
        and ticket["commit"] == COMMIT
        and ticket["release"] == run["release_sha256"] == RELEASE
        and ticket["source"] == run["source"] == SOURCE
        and ticket["billing"] == BILLING
        and all(_hash(ticket[k]) for k in ("panel", "cases", "suffixes"))
        and ticket["cases"] != ticket["suffixes"]
        and all(_hash(ticket[k][rid]) for k in ("canonical", "scores"))
        and ticket["target_positions"] == 10**10
        and ticket["minimum_hours"] == 500
        and re.fullmatch(r"[0-9]{3}", ticket["attempts"][rid])
        and int(ticket["attempts"][rid]) >= 6
        and type(minutes) is int
        and 15 <= minutes <= 2880
        and ticket["seed"] == run["seed"] == recipe["seed"] == 42
        and run["requested"] == stop
        and run["world"] == WORLD
        and run["inventory"] == INVENTORY
        and run["screen"] == SCREEN
        and run["long_dev"] == LONG_DEV
        and run["annotations"] is None
        and (run["params"], run["trainable"], run["teacher_params"]) == (PARAMS, TRAINABLE, 0),
        "wrong allocation, reader or release",
    )
    _check(
        "steps" not in recipe
        and _digest(dict(recipe, steps=stop)) == ticket["recipes"][rid]
        and recipe["id"] == rid
        and recipe["cycle"] == 4
        and recipe["arm"] == arm
        and recipe["model"] == "research"
        and recipe["stream"] == {}
        and recipe["pin_steps"] == PINS
        and recipe["pin_hours"] == [24.0]
        and recipe["teacher_sha256"] is None
        and recipe["policy"] == [12, 1024, 65]
        and recipe["architecture"]["size"] == "200m"
        and recipe["answer_norm"] is True
        and recipe["answer_weight"] == 0.05
        and recipe["router_weight"] == recipe["state_weight"] == 0
        and config["alignment"] is True
        and config["teacher_supervision"] is False
        and config["query_mode"] == "evolving"
        and config["local_window"] == 256
        and (
            config["block_size"],
            config["page_size"],
            config["d_model"],
            config["n_heads"],
            config["kv_heads"],
        )
        == (32, 16, 640, 10, 2)
        and (
            arm[1] == "1"
            and "correction_logit" not in config
            or arm[1] == "2"
            and config["correction_logit"] == -3.0
        )
        and all(
            c["hierarchy"] is arm.startswith("H")
            and type(c["rounds"]) is int
            and c["rounds"] == int(arm[1])
            and c["decoder"] == "ar"
            and c["memory"] == "additive"
            and c["retrieval"] == "lexical"
            and c["correction"] == "surviving"
            and c["copy_dim"] == 64
            and c["adjusted"] is True
            and c["refinement"] == "deterministic"
            and c["supervision"] == "none"
            for c in (config, recipe["architecture"])
        ),
        "recipe mismatch",
    )
    return run, minutes


def _inventory(meta):
    # Mirror the global list of bundle starts. The last packet is loaded
    # during the 524K profile, so both final stops can prove the whole root.
    starts = [
        *range(1, 8834, 128),
        8834,
        *range(8835, 10883, 128),
        *range(10883, 11395, 64),
        *range(11395, 11651, 32),
        *range(11651, 11779, 16),
    ]
    names = ["screen" if i == 1 else f"part-{i:05d}" for i in starts if i <= meta["step"]]
    data = meta["data"]
    _check(
        data.keys() == set(names)
        and data["screen"] == SCREEN
        and all(_hash(x) for x in data.values()),
        "unlinked training packets",
    )
    if len(names) == len(starts):
        _check(
            sha256("".join(data[k] for k in names).encode()).hexdigest() == INVENTORY,
            "wrong inventory",
        )


def _point(out, run, step, tokens):
    meta = _read(out, f"step-{step:06d}")
    fields = (
        "recipe",
        "config",
        "release_sha256",
        "source",
        "world",
        "seed",
        "inventory",
        "screen",
        "long_dev",
        "annotations",
    )
    _check(
        all(_same(meta[k], run[k]) for k in fields)
        and _same([meta["step"], meta["tokens"]], [step, tokens])
        and _hash(meta["sha256"])
        and _number(meta["hours"])
        and meta["hours"] > 0,
        "unlinked checkpoint metadata",
    )
    crossing = meta["cost_steps"]
    _check(
        crossing.keys() <= {"24.0"}
        and meta["pins"] == PINS + list(crossing.values())
        and all(type(i) is int and 0 < i <= step for i in crossing.values()),
        "bad cost pins",
    )
    _inventory(meta)
    return meta


def _cursor(meta):
    step = meta["step"]
    return dict(step=step, file=f"step-{step:06d}.pt", sha256=meta["sha256"])


def _rows(out, first, stop, stage, width, origin, before):
    rows = {}
    size = width * 16
    for i, row in enumerate(_lines(out, "training"), 1):
        _check(type(row["step"]) is int and row["step"] == i <= stop, "unexpected training cursor")
        if i == before["step"]:
            _check(
                row["hours"] == before["hours"] and row["tokens"] == before["tokens"],
                "changed predecessor row",
            )
        if i < first:
            continue
        tokens = origin + (i - first + 1) * size
        t = (tokens - 64 * 524288) / (10**10 - 64 * 524288)
        lr = 0.0003 * (0.55 + 0.45 * math.cos(math.pi * t))
        _check(
            _same(
                [row["tokens"], row["stage"], row["width"], row["batch"]],
                [tokens, stage, width, 16],
            )
            and row["packed"] is None
            and all(
                _number(row[k])
                for k in LOSSES | {"background", "lr", "hours", "seconds", "throughput"}
            )
            and math.isclose(row["lr"], lr, rel_tol=1e-12)
            and type(row["answer_count"]) is int
            and 64 <= row["answer_count"] <= 4 * 16 * 22
            and row["router"] == row["state_loss"] == 0
            and math.isclose(
                row["objective"], 0.95 * row["denoise"] + 0.05 * row["answers"], rel_tol=1e-12
            )
            and min(row["denoise"], row["answers"], row["grad"]) >= 0
            and row["seconds"] > 0
            and row["hours"] > 0
            and (i == first or row["hours"] > rows[i - 1]["hours"])
            and math.isclose(row["throughput"] * row["seconds"], size, rel_tol=1e-9),
            "invalid update or objective",
        )
        busy = row["mean_gpu_busy"]
        _check(
            all(
                _number(row[k])
                for k in (
                    "allocated_gib",
                    "reserved_gib",
                    "board_gib",
                    "mean_board_fraction",
                    "peak_board_fraction",
                )
            )
            and 0 < row["allocated_gib"] <= row["reserved_gib"] <= row["board_gib"] <= 80
            and 0 < row["mean_board_fraction"] <= row["peak_board_fraction"] < 0.99
            and (busy is None or _number(busy) and 0 <= busy <= 1),
            "invalid memory or activity",
        )
        rows[i] = row
    _check(stop in rows, "incomplete training log")
    return rows


def _clock(out, start, stop, first, rows, before, after, minutes):
    # Begin at the prior clean exit, never charge the old interrupted 004 tail twice.
    active = []
    history = set()
    prior_max = 0
    for e in _lines(out, "cost"):
        if active or (e["step"] == start and e["event"] == "exit"):
            active.append(e)
        else:
            history.add(e["attempt"])
            prior_max = max(prior_max, e["hours"])
    _check(len(active) >= 3, "missing allocation clock")
    prior = active.pop(0)
    attempt = active[-1]["attempt"]
    expected = []
    for i in range(start + 1, stop + 1):
        if i == first + 1:
            expected.append((i, "replayed"))
        expected.append((i, "update"))
        if i in (first, first + 1, stop) or i % 128 == 0 or i in after["pins"]:
            expected.append((i, "checkpoint"))
        if i in (first, first + 1):
            expected.append((i, "restored"))
    expected.append((stop, "exit"))
    _check(
        _number(prior["hours"])
        and prior["hours"] >= before["hours"]
        and re.fullmatch("[0-9a-f]{32}", prior["attempt"])
        and prior["attempt"] != attempt
        and prior["hours"] >= prior_max
        and attempt not in history
        and re.fullmatch("[0-9a-f]{32}", attempt)
        and len(active) == len(expected),
        "wrong allocation clock",
    )
    prev = prior["hours"]
    for event, (i, action) in zip(active, expected, strict=True):
        now = event["hours"]
        _check(
            event["attempt"] == attempt
            and event["step"] == i
            and event["event"] == action
            and _number(now)
            and now > prev
            and _number(event["epoch"])
            and event["epoch"] > 0,
            "missing or reordered clock event",
        )
        if action == "update":
            _check(prev < rows[i]["hours"] <= now, "unmatched update clock")
        prev = now
    increment = prev - prior["hours"]
    work = math.fsum(rows[i]["seconds"] for i in range(start + 1, stop + 1)) / 450
    _check(0 < work <= increment <= minutes / 7.5, "out-of-bounds trainer cost")
    return dict(
        credited_update_h100h=work,
        trainer_h100h=increment,
        other_trainer_h100h=increment - work,
        events=len(active),
        receipt=_digest([prior, active]),
    )


def _differences(pairs, restart):
    """Flag errors needing relative evidence. Extrema cannot replay torch.allclose."""
    sample = 0.0
    fraction = 0.0
    largest = dict.fromkeys(sorted(LOSSES), 0.0)
    exact = 0
    for ranks, row in pairs:
        _check(type(ranks) is list and len(ranks) == WORLD, "missing rank")
        for r in ranks:
            d = r["loss_differences"]
            _check(
                set(r)
                == {"max_abs", "values", "loss_differences"} | ({"exact"} if restart else set())
                and type(r["values"]) is int
                and r["values"] == 11523
                and set(d) == LOSSES
                and all(_number(v) and v >= 0 for v in (*d.values(), r["max_abs"])),
                "invalid replay diagnostic",
            )
            identical = r["max_abs"] == 0 and not any(d.values())
            _check(not restart or r["exact"] is identical, "wrong replay exactness")
            exact += identical
            sample = max(sample, r["max_abs"])
            for k, delta in d.items():
                # One scalar and an unsigned difference bound the other magnitude.
                _check(
                    delta <= max(1e-5, 0.002 * (abs(row[k]) + delta)), "impossible scalar replay"
                )
                # If the logged result is one endpoint, this smaller bound
                # suffices for either sign of the unrecorded difference.
                fraction = max(fraction, delta / max(1e-5, 0.002 * abs(row[k])))
                largest[k] = max(largest[k], delta)
    return dict(
        rank_updates=WORLD * len(pairs),
        exact_rank_updates=exact,
        values_per_rank_update=11523,
        max_abs_sample=sample,
        max_abs_scalar=largest,
        max_fraction_of_logged_scalar_tolerance=fraction,
        scalar_bound_sufficient=fraction <= 1.0,
        sample_absolute_bound_sufficient=sample <= 1e-5,
        drift_alarm=max(sample, *largest.values()) > 1e-5,
    )


def _restart(out, before, rows, width):
    start = before["step"]
    probe = _read(out, f"restart-{start}")
    discarded = 2 * width * 16
    _check(
        _same(probe["checkpoint"], _cursor(before))
        and probe["world"] == WORLD
        and probe["bucket_cap_mb"] == 64
        and probe["credited_positions"] == probe["discarded_positions"] == discarded
        and [e["step"] for e in probe["updates"]] == [start + 1, start + 2],
        "missing or unrelated restart",
    )
    checks = _differences([(e["checks"], rows[e["step"]]) for e in probe["updates"]], True)
    return dict(**checks, discarded_positions=discarded, receipt=_digest(probe))


def _summary_matches(record, expected):
    _check(record.keys() == expected.keys(), "changed profile fields")
    for k, x in expected.items():
        y = record[k]
        # Python releases can differ by a few low bits when summing seconds.
        valid = (
            _number(y) and math.isclose(x, y, rel_tol=1e-12) if type(x) is float else _same(y, x)
        )
        _check(valid, "profile mismatch in " + k)


def _profile(out, rows, stage, first, width):
    record = _read(out, f"profile-{width}")
    sample = [rows[i] for i in range(first + 20, first + 120)]
    busy = [x["mean_gpu_busy"] for x in sample if x["mean_gpu_busy"] is not None]
    times = [x["seconds"] for x in sample]
    target = dict(
        stage=stage,
        width=width,
        warmup=20,
        measured=100,
        first=first + 20,
        last=first + 119,
        median_throughput=median(x["throughput"] for x in sample),
        median_seconds=median(times),
        training_throughput=width * 16 * 100 / math.fsum(times),
        peak_board_gib=max(x["board_gib"] for x in sample),
        peak_reserved_gib=max(x["reserved_gib"] for x in sample),
        peak_board_fraction=max(x["peak_board_fraction"] for x in sample),
        mean_board_fraction=mean(x["mean_board_fraction"] for x in sample),
        mean_gpu_busy=mean(busy) if len(busy) == 100 else None,
        gpu_busy_samples=len(busy),
        trainer_hours=rows[first + 119]["hours"] - rows[first + 19]["hours"],
    )
    _summary_matches(record, target)
    _check(record["peak_board_fraction"] < 0.968, "failed profile headroom")
    return record


def _operators(trace):
    phases, ops = trace["phases"], trace["operators"]
    _check(ops.keys() == phases.keys() == PHASES, "trace phases")
    total = Counter()
    for phase, entries in ops.items():
        reduced = Counter()
        for name, counts in entries.items():
            _check(
                name.startswith(("aten.", "profiler.", "c10d.", "AdamW."))
                and counts.keys() <= COUNTERS
                and counts["calls"] > 0
                and all(type(n) is int and n >= 0 for n in counts.values()),
                "operator counter",
            )
            # The local writer calls banded SDPA. Both a fused rectangle
            # (with or without causal savings) and the math backend are valid.
            rectangle = counts.get("fused_attention_rectangle_flops", 0)
            saved = counts.get("fused_causal_savings_estimate", 0)
            _check(
                0 <= saved <= rectangle and rectangle - saved <= counts.get("matrix_flops", 0),
                "inconsistent fused work",
            )
            reduced.update(counts)
        _check(entries and _same(dict(reduced), phases[phase]), "operator sum")
        _check(
            (reduced["matrix_flops"] > 0)
            == (phase in {"forward", "backward", "backward_grad_enabled"}),
            "missing or unexpected matrix work",
        )
        total.update(reduced)
    _check(_same({key: total[key] for key in COUNTERS}, trace["total"]), "phase sum")
    return total


def _workers(trace, width, work):
    workers = trace["workers"]
    _check(_same([w["rank"] for w in workers], list(range(WORLD))), "invalid trace ranks")
    # Two streamed rows per rank. Only the first two queries per row have no
    # background. Each remaining query has 2 KV heads x 128 mass coordinates.
    mass = dict(
        coordinates=2 * (width // 32 - 2) * 256,
        batches=2 * width // 4096,
        nonpositive=0,
        nonfinite=0,
        flagged=0,
        eps_multiple=16,
    )
    logical = dict(
        parameters=4 * PARAMS,
        buffers=0,
        teacher=0,
        gradients=4 * TRAINABLE,
        optimizer=8 * TRAINABLE + 237 * 4,
    )
    for worker in workers:
        times = worker["instrumented_phase_seconds"]
        _check(
            _same(worker["mass_audit"], mass)
            and _same(worker["logical_bytes"], logical)
            and times.keys() == (PHASES - {"backward_grad_enabled"}) | {"targets"}
            and all(_number(t) and t >= 0 for t in times.values())
            and all(
                type(worker[key]) is int and worker[key] > 0
                for key in (
                    "matrix_flops",
                    "allocated_peak_bytes",
                    "reserved_peak_bytes",
                    "process_peak_rss_bytes",
                )
            )
            and worker["allocated_peak_bytes"] <= worker["reserved_peak_bytes"] <= 80 * 2**30,
            "bad worker trace, memory or mass audit",
        )
    _check(sum(w["matrix_flops"] for w in workers) == work, "rank sum")
    return dict(
        workers=len(workers),
        mass_coordinates=WORLD * mass["coordinates"],
        peak_allocated_bytes=max(w["allocated_peak_bytes"] for w in workers),
        peak_reserved_bytes=max(w["reserved_peak_bytes"] for w in workers),
    )


def _trace(out, rows, run, stage, first, width, after, profile):
    step = first + 1
    row = rows[step]
    raw = _file(out, f"execution-{width}.json").read_bytes()
    data = _parse(raw)
    replay = _read(out, f"replay-{width}")
    point = _point(out, run, step, row["tokens"])
    size = width * 16
    _check(
        _same(replay, point["replays"][str(stage)])
        and _same(point["replays"], after["replays"])
        and point["data"].items() <= after["data"].items()
        and replay["execution_sha256"] == sha256(raw).hexdigest()
        and replay["step"] == data["step"] == step
        and data["version"] == VERSION
        and data["world"] == WORLD
        and data["width"] == width
        and data["batch"] == 16
        and data["positions"] == size
        and point["hours"] == row["hours"]
        and row["seconds"] == data["replay_seconds"]
        and _number(data["instrumented_seconds"])
        and data["instrumented_seconds"] > 0,
        "unlinked execution replay",
    )
    differences = _differences([(replay["checks"], row)], False)
    total = _operators(data)
    work = total["matrix_flops"]
    hardware = _workers(data, width, work)
    rate = profile["training_throughput"]
    unit = work / size
    unmasked = unit + total["fused_causal_savings_estimate"] / size
    cost = _read(out, f"cost-profile-{width}")
    _summary_matches(
        cost,
        dict(
            version=VERSION,
            sample_step=step,
            width=width,
            sampled_positions=size,
            world=WORLD,
            matrix_flops_per_position=unit,
            unmasked_matrix_flops_per_position=unmasked,
            estimated_global_matrix_tflops=unit * rate / 1e12,
            estimated_per_gpu_matrix_tflops=unit * rate / 1e12 / WORLD,
            measured_positions_per_second=rate,
            measured_peak_board_gib=profile["peak_board_gib"],
            mean_board_fraction=profile["mean_board_fraction"],
            mean_gpu_busy=profile["mean_gpu_busy"],
        ),
    )
    return dict(
        **differences,
        **hardware,
        sample_step=step,
        matrix_flops=work,
        unmasked_matrix_flops_per_position=unmasked,
        positions=size,
        instrumented_seconds=data["instrumented_seconds"],
        matrix_flops_per_position=unit,
        estimated_per_gpu_matrix_tflops=cost["estimated_per_gpu_matrix_tflops"],
        execution_sha256=replay["execution_sha256"],
    )


def _attest(out, arm, start, stop, ticket):
    _check(arm in ("F1", "F2", "H1", "H2") and out.resolve(strict=True) == out, "reader path")
    stage, first, width, origin = _geometry(start, stop)
    status = _file(out, "status").read_text().strip()
    held = status == "held at development gate"
    _check(status == "complete" or (held and stop in ENDS), "incomplete allocation")
    run, minutes = _identity(out, arm, stop, ticket)
    prior_width = width // 2 if start == first - 1 else width
    rid = out.name
    prior = dict(
        **_read(out, f"profile-{prior_width}"),
        cost=_read(out, f"cost-profile-{prior_width}"),
        id=rid,
        policy=None,
        stream=[4096, 16],
    )
    _check(_digest(prior) == ticket["profiles"][rid], "wrong predecessor profile")
    begin = origin + (start - first + 1) * 16 * width
    positions = (stop - start) * 16 * width
    before = _point(out, run, start, begin)
    after = _point(out, run, stop, begin + positions)
    _check(
        _digest(_cursor(before)) == ticket["cursors"][rid]
        and before["cost_steps"].items() <= after["cost_steps"].items()
        and before["data"].items() <= after["data"].items()
        and _same(_read(out, "latest"), _cursor(after))
        and not before.get("blocked")
        and (after.get("blocked") == stop if held else not after.get("blocked"))
        and after["replays"].keys() == {str(i) for i in range(stage + 1)}
        and before["replays"].keys() == {str(i) for i in range(stage + int(start >= first))}
        and all(_same(v, after["replays"][k]) for k, v in before["replays"].items()),
        "wrong checkpoint or replay chain",
    )
    _check(_file(out, _cursor(after)["file"]).stat().st_size > 0, "missing checkpoint payload")
    if held:
        _check(
            _same(_read(out, "blocked"), dict(step=stop, reason="development gate")),
            "wrong hold marker",
        )
    else:
        _check(not (out / "blocked.json").exists(), "conflicting hold marker")
    rows = _rows(out, first, stop, stage, width, origin, before)
    _check(
        rows[stop]["hours"] == after["hours"]
        and rows[stop]["dev_metric"] == "causal"
        and _number(rows[stop]["dev"])
        and rows[stop]["dev"] > 0,
        "wrong endpoint history",
    )
    clock = _clock(out, start, stop, first, rows, before, after, minutes)
    restart = _restart(out, before, rows, width)
    profile = _profile(out, rows, stage, first, width)
    trace = _trace(out, rows, run, stage, first, width, after, profile)
    clock["instrumented_h100h"] = trace["instrumented_seconds"] / 450 if start < first else 0.0
    _check(
        clock["instrumented_h100h"] <= clock["other_trainer_h100h"], "missing uncredited trace time"
    )
    current = [rows[i] for i in range(start + 1, stop + 1)]
    _check(
        _same(_read(out, "latest"), _cursor(after))
        and _file(out, "status").read_text().strip() == status,
        "endpoint moved",
    )
    result = dict(
        arm=arm,
        start=start,
        stop=stop,
        kind="stage_end" if stop in ENDS else "profile",
        status=status,
        width=width,
        positions=positions,
        cumulative_positions=after["tokens"],
        allocation=dict(
            updates=len(current),
            training_throughput=positions / (clock["credited_update_h100h"] * 450),
            peak_board_fraction=max(r["peak_board_fraction"] for r in current),
            peak_board_gib=max(r["board_gib"] for r in current),
        ),
        restart=restart,
        profile=profile,
        trace=trace,
        clock=clock,
        drift_alarm=restart["drift_alarm"] or trace["drift_alarm"],
    )
    result["receipt"] = _digest([ticket, before, after, rows, result])
    return result


def attest(out: Path, arm: str, start: int, stop: int, ticket: dict) -> dict:
    """Verify one closed reader against an externally authenticated allocation ticket."""
    try:
        return _attest(out, arm, start, stop, ticket)
    except (
        OSError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise ValueError("missing or malformed width evidence") from exc
