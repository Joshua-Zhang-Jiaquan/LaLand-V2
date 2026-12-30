"""Private artifact writer and independent CPU replay from raw shards and timing samples."""

import math

from data import check
from evaluation.long_context import digest, is_hash
from finalist_dev import clocks, development, profiler
from . import contract as c


def _name(index):
    return f"measurement-{index:03d}.json"


def _nonnegative(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _document(row, decoder, family):
    """Validate both live causal contexts before any domain mean can conceal bad rows."""
    required = {"nll", "first", "accuracy", "first_accuracy"}
    if decoder == "diffusion":
        required.add("masked")
    if family is None:
        required.add("background")
    for length in ("short", "long"):
        scores = row.get(length)
        check(
            type(scores) is dict
            and required <= scores.keys() <= required | {"background"}
            and all(_nonnegative(v) for v in scores.values())
            and scores["accuracy"] <= 1
            and scores["first_accuracy"] <= 1,
            "invalid per-document development score",
        )


def _distribution(workers, item):
    check(len(workers) == c.WORLD, "missing rank")
    common = None
    examples = []
    for rank, worker in enumerate(workers):
        part = worker["shard"]["part"]
        hw = worker["hardware"]
        check(
            rank == worker["rank"] == part["rank"]
            and part["world"] == c.WORLD
            and part["split"] == "development"
            and part["panel"] == c.PANEL
            and part["tokenizer"] == c.TOKENIZER
            and part["span"] == 16384
            and part["decoder"] == item["decoder"]
            and part.get("family") == item["family"]
            and part["retrieve"] is True
            and not part["constructed"]
            and not part.get("oracle")
            and not part.get("head_off")
            and "H100" in hw["device"]
            and hw["torch"]
            and hw["cuda"]
            and hw["precision"] == "bf16"
            and hw["gpus"] == 1
            and clocks.positive(worker["seconds"]),
            "wrong development rank, hardware or panel",
        )
        if common is None:
            common = hw
        check(hw == common, "mixed hardware")
        for r in part["rows"]:
            check(
                type(r["id"]) is int
                and (r["id"] // 2) % c.WORLD == rank
                and type(r["tokens"]) is int
                and type(r["bytes"]) is int
                and r["bytes"] > 0
                and is_hash(r["source"])
                and is_hash(r["suffix"]),
                "changed document rank or commitment",
            )
            _document(r, item["decoder"], item["family"])
            examples.append(["suffix", r["domain"], r["id"], r["source"], r["suffix"], r["bytes"]])
        for r in part["trials"]:
            j = r["id"]
            p = 128 * int((0.5 + j % 10) / 10 * (16384 // 128 - 3))
            check(
                type(j) is int
                and j % c.WORLD == rank
                and is_hash(r["source"])
                and r["gap"] == 16384 - 52 - p,
                "changed trial rank, gap or commitment",
            )
            check(
                _nonnegative(r.get("nll"))
                and all(
                    type(r.get(k)) is int and r[k] in (0, 1)
                    for k in ("exact", "removed", "latest", "unrelated", "stale", "first")
                ),
                "invalid per-trial development score",
            )
            examples.append(["binding", r["domain"], j, r["source"], r["gap"]])
    return common, digest(sorted(examples))


def summarize(plan, index, record):
    """Recalculate every published scalar from retained evidence."""
    item = plan["items"][index]
    c.model_identity(item, record["identity"], plan["code"]["loader"])
    check(
        set(record) == {"identity", "workers", "rescore", "serving", "profile_seconds", "seconds"}
        and clocks.positive(record["profile_seconds"])
        and clocks.positive(record["seconds"])
        and record["profile_seconds"] < record["seconds"],
        "invalid worker accounting",
    )
    hardware, cases = _distribution(record["workers"], item)
    check(
        all(r["identity"] == record["identity"] for r in record["workers"]),
        "inconsistent rank loads",
    )
    checkpoint = item["sha256"]
    rescore = development.aggregate([r["shard"] for r in record["workers"]], checkpoint=checkpoint)
    check(rescore == record["rescore"], "development readback mismatch")
    score = development.scores(
        rescore["development"], family=item["family"], decoder=item["decoder"]
    )
    pricing = profiler.score(record["serving"], checkpoint=checkpoint, manifest=plan["manifest"])
    check(pricing["hardware"] == hardware, "different serving hardware")
    cells = record["serving"]["cells"]
    measured = sum(
        s["full_prefill_seconds"] + s["request_seconds"] for cell in cells for s in cell["samples"]
    )
    check(measured <= record["profile_seconds"] + 1e-6, "serving samples exceed wall time")
    for cell in cells:
        check(
            0 < cell["peak_allocated_bytes"] <= cell["peak_reserved_bytes"]
            and cell["process_peak_rss_bytes"] > 0
            and (
                cell["meter"] is None
                or all(math.isfinite(v) and v >= 0 for v in cell["meter"].values())
            ),
            "invalid memory accounting",
        )
    return dict(
        index=index,
        arm=item["arm"],
        step=item["step"],
        checkpoint=checkpoint,
        positions=item["positions"],
        price=pricing["seconds_per_token"],
        peak_reserved_bytes=max(cell["peak_reserved_bytes"] for cell in cells),
        complete_meter=all(cell["meter"] is not None for cell in cells),
        power_available=all(cell["summary"]["board_watts"] is not None for cell in cells),
        by_batch=pricing["by_batch"],
        causal=rescore["development"]["causal"],
        domains=score,
        hardware=hardware,
        cases=cases,
        profile_seconds=record["profile_seconds"],
        seconds=record["seconds"],
        allocated_h100_hours=c.WORLD * record["seconds"] / 3600,
    )


def _index(plan, expected, entries, seconds):
    check(
        [r["index"] for r in entries] == c.indices(plan)
        and len({r["cases"] for r in entries}) == 1
        and all(r["hardware"] == entries[0]["hardware"] for r in entries),
        "changed model order, workload or documents",
    )
    check(
        clocks.positive(seconds) and sum(r["seconds"] for r in entries) <= seconds + 1e-9,
        "invalid total wall clock",
    )
    return dict(
        protocol=c.VERSION,
        plan=expected,
        split="development",
        entries=entries,
        world=c.WORLD,
        serving_rank=0,
        worker_seconds=seconds,
        observed_h100_hours=seconds * c.WORLD / 3600,
        profile_h100_hours=sum(r["profile_seconds"] for r in entries) * c.WORLD / 3600,
    )


def store(out, plan, index, record):
    value = summarize(plan, index, record)
    path = out / _name(index)
    pin = c.save(path, record)
    check(value == summarize(plan, index, c.read(path, pin)), "entry replay")
    return pin, value


def finish(out, plan, expected, stored, seconds):
    selected = c.indices(plan)
    check(set(stored) == set(selected), "incomplete output")
    entries = [stored[i][1] for i in selected]
    files = {_name(i): stored[i][0] for i in selected}
    files["index.json"] = c.save(out / "index.json", _index(plan, expected, entries, seconds))
    check(all(c.sha(out / name) == pin for name, pin in files.items()), "changed measurements")
    return c.save(
        out / "complete.json",
        dict(protocol=c.VERSION, split="development", plan=expected, files=files),
    )


def verify(plan_path, *, expected, out, receipt):
    """Read only the approved packet. No checkpoint contents, prompts or training store needed."""
    plan = c.load_plan(plan_path, expected)
    check(is_hash(receipt) and out.is_dir() and not out.is_symlink(), "missing protected evidence")
    final = c.read(out / "complete.json", receipt)
    files = final["files"]
    names = {_name(i) for i in c.indices(plan)} | {"index.json"}
    check(
        final == dict(protocol=c.VERSION, split="development", plan=expected, files=files)
        and set(files) == names
        and all(is_hash(p) for p in files.values())
        and {p.name for p in out.iterdir()} == names | {"complete.json"},
        "missing or unexpected artifact",
    )
    measured = {}
    entries = []
    for i in c.indices(plan):
        row = c.read(out / _name(i), files[_name(i)])
        entries.append(summarize(plan, i, row))
        measured[i] = row
    index = c.read(out / "index.json", files["index.json"])
    check(index == _index(plan, expected, entries, index["worker_seconds"]), "invalid summary")
    arms = {}
    for name, mapping in plan["arms"].items():
        a, b = mapping["gpu_hours"], mapping["positions"]
        row = arms[name] = dict(
            serving=dict(positions=measured[b]["serving"]), terminal_rescore=measured[b]["rescore"]
        )
        if a != b:
            row.update(rescore=measured[a]["rescore"])
            row["serving"]["gpu_hours"] = measured[a]["serving"]
    return dict(receipt=receipt, index=index, arms=arms)
