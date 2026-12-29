"""Score one or more frozen 200M pilot and research checkpoints on development data."""

import argparse
import gc
import hashlib
import os
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import model
from data import bundle_path, bundles, check, read, save, schedule, sha
from . import controls, development, diagnose, linked

# Legacy normalization screen release. Its frozen architecture remains byte-identical
# to the pilot even after the training package acquires research variants.
OBJECTIVE_SOURCE = "84914a5fc22c04b9d2d820556695a4993811ed62af2ea158bc87d51eff12b9c8"
INVENTORY = "bf70033b4fef221b14537149dc092c686fe650ccf1ccb6ab592c8001d003486e"


def source_id():
    files = ("__init__.py", "development.py", "linked.py", "controls.py", "score_checkpoint.py")
    source = (
        diagnose.evaluator_identity()
        + linked.LINKS
        + "".join(sha(Path(__file__).with_name(x)) for x in files)
    )
    return hashlib.sha256(source.encode()).hexdigest()


def _validate_research(meta, root):
    from training.config import Recipe, identity, releases

    step = meta["step"]
    check(
        type(step) is int and 128 <= step <= len(tuple(schedule())), "requires a completed screen"
    )
    recipe = Recipe(steps=step, **meta["recipe"])
    objective = recipe.model == "legacy_b" and meta["source"] == OBJECTIVE_SOURCE
    fixed = recipe.fixed()
    if objective:
        fixed.pop("stream", None)
    check(
        fixed == meta["recipe"] and meta["seed"] == recipe.seed and meta["world"] == 8,
        "training recipe",
    )
    check(objective or meta["source"] == identity(recipe.model), "unknown trainer source")
    if recipe.model == "legacy_b":
        cfg = model.pilot(True)
    else:
        if recipe.model == "controls":
            from controls import preset
        else:
            from architecture import preset

        cfg = preset(**{"size": "200m", **recipe.architecture})
    check(meta["config"] == asdict(cfg), "inconsistent architecture")
    check(meta["tokens"] == sum(n * b for _, n, b in list(schedule())[:step]), "training cursor")
    verified = releases(root)
    expected = {
        bundle_path(root, i).name: verified[bundle_path(root, i).name]
        for i, *_ in bundles()
        if i <= step
    }
    check(
        meta["inventory"] == INVENTORY
        and meta["screen"] == diagnose.SCREEN
        and meta["long_dev"] == diagnose.LONG_DEV
        and meta["data"] == expected,
        "trainer inventory",
    )
    return recipe


def _validate(path, root):
    check(path.is_file() and path.suffix == ".pt", "missing checkpoint")
    metadata = read(path.with_suffix(".json"))
    if "recipe" not in metadata:
        _, meta, h = diagnose.receipt(path, root)
        return meta, h, None
    h = metadata.pop("sha256")
    recipe = _validate_research(metadata, root)
    return metadata, h, recipe


def _gather(item):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, item)
    return values


def load(path, root, device, rank):
    meta, h, recipe = _validate(path, root)
    code = source_id()
    checks = _gather((meta, h, code))
    check(all(item == checks[0] for item in checks), "rank identity disagreement")
    if rank == 0:
        check(sha(path) == h, "checkpoint digest mismatch")
    dist.barrier()
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(raw["meta"] == meta and bool(raw["optimizer"]["state"]), "checkpoint receipt mismatch")
    with torch.device(device):
        m = (
            model.LaLaLanD(model.Config(**meta["config"])).float()
            if recipe is None
            else recipe.build()
        )
    expected = m.state_dict()
    check(
        all(
            name in expected and v.dtype == expected[name].dtype for name, v in raw["model"].items()
        ),
        "checkpoint parameter dtype",
    )
    m.load_state_dict(raw["model"], strict=True)
    if recipe is None or recipe.model == "legacy_b":
        check(m.owners() == dict(H=99511040, L=100124800), "pilot parameter count")
    check(
        torch.stack(
            [torch.isfinite(v).all() for v in m.state_dict().values() if v.is_floating_point()]
        )
        .all()
        .item(),
        "nonfinite checkpoint",
    )
    ident = dict(
        arm=meta["arm"] if recipe is None else recipe.id,
        model="pilot" if recipe is None else recipe.model,
        positions=meta["tokens"],
        step=meta["step"],
        seed=meta["seed"],
        parameters=sum(p.numel() for p in m.parameters()),
        copy_dim=getattr(m.cfg, "copy_dim", 0),
        source=meta["source"],
        sha256=h,
        evaluator=code,
    )
    return m.eval(), ident


def _write(directory, items):
    files = {}
    for name, contents in items.items():
        save(directory / name, contents)
        check(read(directory / name) == contents, "failed output verification")
        files[name] = sha(directory / name)
    return files


def _complete(directory, files):
    check(all(sha(directory / file) == digest for file, digest in files.items()), "changed output")
    save(directory / "complete.json", dict(split="development", files=files))
    check(read(directory / "complete.json")["files"] == files, "failed completion receipt")


def _head_effect(rows):
    """Fixed-route language contrast, stratified by all four natural domains."""
    rng = np.random.default_rng(42)
    indices = rng.integers(0, 64, size=(4, 10000, 64))
    result = {}
    for key in ("short", "long"):
        delta = np.array([row[key]["head_off_nll"] - row[key]["nll"] for row in rows]).reshape(
            4, 64
        )
        samples = delta[np.arange(4)[:, None, None], indices].mean((0, 2))
        result[key] = dict(
            estimate=float(delta.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist()
        )
    return result


def _publish(out, identity, parts, workers):
    is_control = identity.get("model") == "controls"
    report = (controls if is_control else linked).linked_aggregate([p["linked"] for p in parts])
    rows = dict(linked=report.pop("records"))
    payload = dict(checkpoint=identity, split="development", linked=report, **workers)
    if parts[0]["language"] is not None:
        language = (controls if is_control else development).aggregate(
            [p["language"] for p in parts]
        )
        rows["language"] = language.pop("rows")
        if report.get("head_off"):
            language["head_off_minus_live_nll"] = _head_effect(rows["language"])
        payload["language"] = language
    out.mkdir()
    files = _write(out, {"aggregate.json": payload, "rows.json": rows})
    _complete(out, files)
    return dict(
        directory=out.name,
        checkpoint=identity,
        aggregate=files["aggregate.json"],
        complete=sha(out / "complete.json"),
    )


def execute(args, rank, world):
    start = time.perf_counter()
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        check(not any(args.out.iterdir()), "use fresh output")
        with (args.out / "running").open("x") as f:
            f.write("frozen linked development\n")
    dist.barrier()
    device = torch.device("cuda", rank)
    entries = []
    seen = set()
    for i, path in enumerate(args.checkpoint):
        checkpoint_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        m, identity = load(path, args.data, device, rank)
        check(identity["sha256"] not in seen, "duplicate checkpoint")
        seen.add(identity["sha256"])
        if rank == 0:
            print("frozen development", i, identity, flush=True)
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            head_off = bool(args.head_off and getattr(m.cfg, "copy_dim", 0))
            if rank == 0 and args.head_off and not head_off:
                print("head-off unavailable on a model without the optional copy head", flush=True)
            is_control = identity["model"] == "controls"
            link_api = controls if is_control else linked
            language_api = controls if is_control else development
            extra = {} if is_control else {"head_off": head_off}
            panel = link_api.linked_evaluate(m, args.data, rank, world, args.oracle, **extra)
            language = (
                language_api.evaluate(m, args.data, rank, world, 16384, False, **extra)
                if args.language
                else None
            )
        torch.cuda.synchronize(device)
        parts = _gather(
            dict(
                linked=panel,
                language=language,
                seconds=time.perf_counter() - checkpoint_start,
                reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
            )
        )
        if rank == 0:
            workers = dict(
                world=world,
                precision="bf16",
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                peak_reserved_gib=max(p["reserved_gib"] for p in parts),
                worker_seconds=max(p["seconds"] for p in parts),
            )
            entry = _publish(args.out / f"{i:03d}", identity, parts, workers)
            entries.append(entry)
            print("verified", entry["directory"], entry["aggregate"], flush=True)
        del m, panel, language, parts
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    if rank == 0:
        files = _write(
            args.out,
            {
                "index.json": dict(
                    split="development",
                    oracle=args.oracle,
                    head_off_requested=args.head_off,
                    language=args.language,
                    entries=entries,
                    seconds=time.perf_counter() - start,
                )
            },
        )
        files.update(
            {entry["directory"] + "/complete.json": entry["complete"] for entry in entries}
        )
        _complete(args.out, files)
        (args.out / "running").unlink()
        print("development evaluation complete", len(entries), flush=True)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", action="extend", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--oracle", action="store_true", help="also compare correct and wrong forced pairs"
    )
    parser.add_argument(
        "--language", action="store_true", help="also score 256 matched 4K/16K suffixes"
    )
    parser.add_argument(
        "--head-off", action="store_true", help="also disable the copy head on the same read"
    )
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    check(
        world == torch.cuda.device_count() == 8 and rank == int(os.environ["RANK"]),
        "one 8-H100 node required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "H100 BF16 required",
    )
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        execute(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
