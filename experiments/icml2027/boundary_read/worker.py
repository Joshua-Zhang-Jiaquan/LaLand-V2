"""CPU-only paired replay with private, independently pinned progress and terminal receipts."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from time import monotonic

import numpy as np
import torch

import controls
from architecture import archive
from data import PANEL, TOKENIZER, read, sha
from evaluate import panel
from ops.controller import save
from query_replay import binding
from query_replay.binding import require
from training import config

from . import measure, routes

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DESIGN = "8587f95b4467e8ac80d91f531ff4426da1bd5394c0fbd09b6f8820aa0f5ffb7e"
SCREENS = {
    37: "eebdfce1e8c2a02211559205df500b44f9cafa0b1c604384a30b008567856a78",
    38: "f6dbea25eda96665daf241c3af9228a9fa6c5111662e33b7e408bbfc12a47aac",
}
MULTIPROBE = {
    37: "2c1593411affe65559bf5063c82e9bcd33001c6548915a6455b9b2661329e7e0",
    38: "99ccc920580fb330301866827fd3f0578da1af32d0a509e9fa08a552dc3424ce",
}
FILES = ("__init__.py", "kernel.py", "routes.py", "measure.py", "worker.py")
COUNT = 40


def digest(item):
    return sha256(
        json.dumps(item, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def pinned(path, pin):
    require(
        path.is_file() and path.resolve() == path and path.stat().st_size < 2_000_000,
        "Invalid receipt",
    )
    buf = path.read_bytes()
    require(sha256(buf).hexdigest() == pin, "Unexpected file digest")
    return json.loads(buf)


def references(slot):
    screen = binding.SCREENS / (binding.recipe(slot)["id"] + ".json")
    require(screen.resolve() == screen, "Unexpected report location")
    record, _ = binding.report(slot, screen.read_bytes(), SCREENS[slot], PANEL, TOKENIZER)
    ref = pinned(binding.SCREENS / f"multiprobe-{slot}.json", MULTIPROBE[slot])
    binding._expect(
        ref,
        version="query-multiprobe-dev-v1",
        slot=slot,
        family=binding.SLOTS[slot][0],
        report=SCREENS[slot],
        source=binding.SOURCE,
        panel=PANEL,
        precision="float32",
        device="cpu",
        step=512,
        span=16384,
        split="development",
        checkpoint=record["checkpoint"],
    )
    return record, ref


def identity(slot):
    require(
        sha(HERE / "DESIGN.md") == DESIGN
        and config.identity("controls") == binding.SOURCE
        and torch.get_num_threads() == 1
        and torch.get_float32_matmul_precision() == "highest"
        and torch.get_default_dtype() == torch.float32
        and measure.HISTORIES == ("intact", "removed")
        and routes.POOL == 1019,
        "Unrecognized protocol or execution policy",
    )
    record, _ = references(slot)
    files = [HERE / name for name in FILES] + [HERE.parent / "ops/controller.py"]
    for name in ("query_replay", "query_coverage", "query_multiprobe"):
        files.extend((HERE.parent / name).glob("*.py"))
    require(all(p.is_file() and p.resolve() == p for p in files), "Missing code")
    runtime = digest({p.relative_to(HERE.parent).as_posix(): sha(p) for p in files})
    return dict(
        protocol="answer-boundary-dev-v1",
        version=1,
        slot=slot,
        family=binding.SLOTS[slot][0],
        step=512,
        span=16384,
        source=binding.SOURCE,
        runtime=runtime,
        design=DESIGN,
        checkpoint=record["checkpoint"],
        report=SCREENS[slot],
        reference=MULTIPROBE[slot],
        panel=PANEL,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device="cpu",
        precision="float32",
        split="development",
        exploratory=True,
        eligible_for_nomination=False,
        scheduled_training=False,
        arms=list(routes.ARMS),
        pairs=COUNT,
        seed=20261230,
        draws=10000,
    )


def private(path):
    require(
        path.is_absolute()
        and path.resolve() == path
        and not path.is_relative_to(REPO)
        and path.is_dir()
        and path.stat().st_uid == os.geteuid()
        and stat.S_IMODE(path.stat().st_mode) == 0o700,
        "Private directory required",
    )


@contextmanager
def exclusive(folder, new):
    private(folder.parent)
    if new:
        folder.mkdir(mode=0o700)
    private(folder)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def proof(folder, source, pin):
    private(folder)
    rec = pinned(folder / "progress.json", pin)
    require(
        type(rec) is dict
        and set(rec) == {"rows", "seconds", "source"}
        and digest(rec["source"]) == digest(source)
        and type(rec["rows"]) is list
        and 1 <= len(rec["rows"]) <= COUNT
        and type(rec["seconds"]) is float
        and 0 < rec["seconds"] < 1e9,
        "Progress record invalid",
    )
    return rec


def terminal(folder, source, pin):
    private(folder)
    stamp = pinned(folder / "complete.json", pin)
    require(
        type(stamp) is dict
        and set(stamp) == {"source", "progress"}
        and digest(stamp["source"]) == digest(source),
        "Terminal source mismatch",
    )
    rec = proof(folder, source, stamp["progress"])
    require(len(rec["rows"]) == COUNT, "Incomplete terminal packet")
    return rec


def load_model(slot, path, source):
    """Authenticate before mmap and verify the mapped model state and all regenerated buffers."""
    require(path.resolve() == path, "Noncanonical payload")
    table, cfg, _, checksum = binding.load(slot, source["report"], path)
    require(checksum == source["checkpoint"], "Different model")
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(
        dict(raw["meta"], sha256=checksum) == read(path.with_suffix(".json"))
        and torch.equal(table, raw["model"]["table.weight"]),
        "Different payload during load",
    )
    with torch.device("meta"):
        model = controls.build_model(cfg)
    model.load_state_dict(raw["model"], strict=True, assign=True)
    model.hash_planes = archive.projections(cfg.embed_width, cfg.index_seed, "cpu")
    require(
        list(dict(model.named_buffers())) == ["hash_planes"]
        and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
        and sum(p.numel() for p in model.parameters()) == references(slot)[0]["params"]
        and sha(path) == checksum,
        "Incorrect parameters or archive",
    )
    return model.eval()


def run(a, source):
    folder = a.out
    require(
        not folder.is_relative_to(a.data) and not folder.is_relative_to(a.checkpoint.parent),
        "Keep private receipts outside the inputs",
    )
    with exclusive(folder, a.resume is None):
        require(not (folder / "complete.json").exists(), "Finished directory")
        path = folder / "progress.json"
        require(not path.is_symlink(), "Unexpected private path")
        rec = proof(folder, source, a.resume) if a.resume else dict(rows=[], seconds=0.0)
        rows = rec["rows"]
        docs = panel(a.data)
        model = load_model(a.slot, a.checkpoint, source)
        start = monotonic()
        pin = a.resume
        for i, (key, prompts, target) in enumerate(measure.inputs(docs)):
            if i < len(rows):
                measure.unpack(rows[i], key, target, model.cfg.text_vocab)
                continue
            require(i == len(rows) and i < COUNT, "Unexpected probe")
            row = measure.run_case(model, key, prompts, target)
            measure.unpack(row, key, target, model.cfg.text_vocab)
            rows.append(row)
            save(path, dict(source=source, rows=rows, seconds=rec["seconds"] + monotonic() - start))
            pin = sha(path)
            print("sealed unit", len(rows), COUNT, pin, flush=True)
        del model
        require(
            source == identity(a.slot)
            and sha(a.checkpoint) == source["checkpoint"]
            and len(rows) == COUNT
            and rows == proof(folder, source, pin)["rows"],
            "Input drift",
        )
        panel(a.data)
        final = folder / "complete.json"
        save(final, dict(progress=pin, source=source), exclusive=True)
        end = sha(final)
        require(terminal(folder, source, end)["rows"] == rows, "Corrupted completion")
        print("complete", end, flush=True)


def configure():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("mode", choices=("identity", "preflight", "run"))
    p.add_argument("--slot", type=int, choices=(37, 38), required=True)
    for key in ("data", "out", "checkpoint"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--expected")
    p.add_argument("--resume")
    a = p.parse_args()
    configure()
    with torch.inference_mode(), torch.autocast("cpu", enabled=False):
        source = identity(a.slot)
        if a.mode == "identity":
            print("identity", a.slot, digest(source))
            return
        require(
            a.expected == digest(source)
            and a.checkpoint is not None
            and a.data is not None
            and a.data.resolve() == a.data,
            "Expected registered inputs",
        )
        if a.mode == "preflight":
            model = load_model(a.slot, a.checkpoint, source)
            require(len(list(measure.inputs(panel(a.data)))) == COUNT, "Panel mismatch")
            print("ready", a.slot, model.cfg.family, source["checkpoint"])
            return
        require(a.out is not None and a.out.resolve() == a.out, "Private output required")
        run(a, source)


if __name__ == "__main__":
    main()
