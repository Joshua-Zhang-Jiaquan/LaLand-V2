"""Publish a pair only after the model, every optimizer shard and RNG verify."""

import json
import os
import shutil
import socket
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist

from .data import checksum
from .hl_config import check_counts, digest, identity, ownership
from .hl_model import Pair


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def gather(obj):
    if world() == 1:
        return [obj]
    values = [None] * world()
    dist.all_gather_object(values, obj)
    return values


def together(fn, leader=False):
    error = result = None
    if not leader or not rank():
        try:
            result = fn()
        except Exception as exc:
            error = f"rank {rank()}: {type(exc).__name__}: {exc}"
    errors = gather(error)
    if any(errors):
        raise RuntimeError("Collective operation failed on " + " | ".join(filter(None, errors)))
    return result


def publish(path, info):
    tmp = path.with_name("." + path.name + "." + uuid4().hex)
    tmp.write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False))
    tmp.replace(path)


@contextmanager
def exclusive(out, attempt):
    lock = out / ".writer"

    def claim():
        out.mkdir(parents=True, exist_ok=True)
        with lock.open("x") as f:
            json.dump([attempt, socket.gethostname(), os.getpid()], f)

    together(claim, True)
    try:
        yield
    finally:
        if not rank():
            lock.unlink(missing_ok=True)


def savefile(path, state):
    torch.save(state, path)
    return checksum(path)


def loadfile(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def verify(path, expected=None, training=False):
    path = Path(path)
    file = path / "complete.json"
    m = json.loads(file.read_text())
    if m.pop("digest") != digest(m) or m["version"] != "hl_pair_v1" or m["source"] != identity():
        raise ValueError("Incompatible pair or code digest")
    if expected is not None and m["run"] != expected:
        raise ValueError("Wrong sampler, configuration or runtime layout")
    check_counts(m["owners"])
    needed = {"L.pt", "H.pt"}
    if training:
        needed.update(f"rank-{i}.pt" for i in range(m["run"]["world"]))
        if m.get("teacher"):
            needed.add("pca.pt")
    for name in needed:
        if checksum(path / name) != m["files"][name]:
            raise ValueError(f"Changed or mixed shard {name}")
    return m


def model_at(path, device="cpu"):
    path = Path(path)
    m = verify(path)
    run = m["run"]
    with torch.device("meta"):
        pair = Pair(run["config"], run["variant"], run["history"])
    for key, module in [("L", pair.low), ("H", pair.high)]:
        module.load_state_dict(loadfile(path / (key + ".pt")), assign=True)
    if ownership(pair) != m["owners"]:
        raise ValueError("Export ownership mismatch")
    pair.gate_scale = m["gate_scale"]
    return pair.to(device).eval(), m


def publish_pair(
    out,
    run,
    step,
    weights,
    local,
    counts,
    gate,
    teacher=None,
    pca=None,
    validation=None,
    retain=False,
):
    dest = out / f"step-{step:08d}"
    temp = out / (".pending-" + gather(uuid4().hex)[0])
    together(lambda: temp.mkdir(), True)

    def write():
        name = f"rank-{rank()}.pt"
        files = {name: savefile(temp / name, local)}
        if not rank():
            for key, module in [("L", "pair.low."), ("H", "pair.high.")]:
                state = {n[len(module) :]: p for n, p in weights.items() if n.startswith(module)}
                if sum(p.numel() for p in state.values()) != counts[key]:
                    raise ValueError(f"{key} parameter count mismatch")
                files[key + ".pt"] = savefile(temp / (key + ".pt"), state)
            if teacher:
                files["pca.pt"] = savefile(temp / "pca.pt", pca)
        return files

    files = {k: v for group in gather(together(write)) for k, v in group.items()}

    def commit():
        if dest.exists():
            raise FileExistsError(dest)
        for name, expected in files.items():
            if checksum(temp / name) != expected:
                raise ValueError("Incomplete pair")
        info = dict(
            version="hl_pair_v1",
            source=identity(),
            run=run,
            step=step,
            files=files,
            owners=counts,
            gate_scale=gate,
            teacher=teacher,
            validation=validation,
            retain=retain,
        )
        publish(temp / "complete.json", dict(info, digest=digest(info)))
        temp.rename(dest)
        registry = out / "checkpoints.json"
        history = (
            json.loads(registry.read_text())
            if registry.exists()
            else dict(best=None, latest=[], milestones=[])
        )
        old = set(history["latest"])
        if history["best"]:
            old.add(history["best"][1])
        history["latest"] = (history["latest"] + [dest.name])[-2:]
        if validation is not None and (not history["best"] or validation < history["best"][0]):
            history["best"] = [validation, dest.name]
        if retain:
            history["milestones"].append(dest.name)
        publish(registry, history)
        keep = set(history["latest"] + history["milestones"])
        if history["best"]:
            keep.add(history["best"][1])
        for name in old - keep:
            if (
                name.startswith("step-")
                and name[5:].isdigit()
                and (out / name / "complete.json").is_file()
            ):
                shutil.rmtree(out / name)

    together(commit, True)
    return dest
