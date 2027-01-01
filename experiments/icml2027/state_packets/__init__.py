"""Snapshot verified training packets and derive the paired worker's 120-update sampler."""

from collections import Counter
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
from types import MappingProxyType, SimpleNamespace

import data
import numpy as np

from confirmation_training.binding import bind
from cycle_four import replay
import state_measure as m
import state_observe as obs
from training import config
from training.objective import Batch
from training.targets import evidence
from vocab_qualify.protocol import check, pin, sha

__all__ = ["Packets", "inventory"]
_LAYOUT = {data.bundle_path(Path("."), p).name: (p, w, b, n) for p, w, b, n in data.bundles()}
_DIR = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY


def _inventory(releases):
    check(
        type(releases) is dict
        and set(releases) == set(_LAYOUT)
        and all(type(x) is str and pin(x) for x in releases.values())
        and sha("".join(releases[k] for k in _LAYOUT).encode()) == config.INVENTORY,
        "wrong training inventory",
    )
    return {k: releases[k] for k in _LAYOUT}


@contextmanager
def _directory(path):
    """Open every directory component relative to the already opened parent."""
    check(
        path.is_absolute() and ".." not in path.parts and path.anchor == "/",
        "absolute path required",
    )
    fd = os.open("/", _DIR)
    try:
        for part in path.parts[1:]:
            nxt = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


def _raw(fd, name, limit, *, exact=False):
    with os.fdopen(
        os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb"
    ) as f:
        s = os.fstat(f.fileno())
        check(
            stat.S_ISREG(s.st_mode)
            and s.st_nlink == 1
            and 0 < s.st_size <= limit
            and (not exact or s.st_size == limit),
            "unexpected file type or size",
        )
        blob = f.read(s.st_size)
        after = os.fstat(f.fileno())
        check(
            len(blob) == s.st_size == after.st_size
            and s.st_ctime_ns == after.st_ctime_ns
            and after.st_nlink == 1,
            "file changed during read",
        )
        return blob


def inventory(root):
    """Read the registered training release files only. No screen payload, panel or evaluation."""
    pins = {}
    for name in _LAYOUT:
        with _directory(Path(root) / name) as fd:
            pins[name] = sha(_raw(fd, "release.json", 8192))
    return _inventory(pins)


@dataclass(frozen=True)
class _Rows(Sequence):
    # Preserve native list equality for evidence checks and isolate every returned row.
    blocks: tuple

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        item = self.blocks[index]
        if isinstance(index, slice):
            return [json.loads(x) for x in item]
        return json.loads(item)


def _packet(path, expected, width, count):
    with _directory(path) as fd:
        release = _raw(fd, "release.json", 8192)
        actual = sha(release)
        check(actual == expected, "changed release")
        info = json.loads(release)
        check(
            type(info) is dict
            and set(info)
            == {"count", "width", "positions", "dev", "tasks", "rows", "tokens", "tokenizer"}
            and info["dev"] is None
            and info["tokenizer"] == data.TOKENIZER
            and pin(info["rows"])
            and pin(info["tokens"])
            and all(type(info[k]) is int for k in ("width", "count", "positions"))
            and (info["width"], info["count"], info["positions"]) == (width, count, width * count),
            "wrong packet geometry or origin",
        )
        rows = _raw(fd, "rows.json", 128 << 20)
        tokens = _raw(fd, "tokens.u32", 4 * width * count, exact=True)

    # Feed the native constructor exactly the buffers that its own checks hash. Private
    # function bindings leave the live trainer's filesystem behavior untouched.
    blobs = {path / "release.json": release, path / "rows.json": rows, path / "tokens.u32": tokens}

    def array(p, *, mode, dtype):
        check(p == path / "tokens.u32" and mode == "r" and dtype == "<u4", "unexpected map")
        return np.frombuffer(blobs[p], dtype=dtype)

    load = bind(
        data.Bundle.__init__,
        read=lambda p: json.loads(blobs[p]),
        sha=lambda p: sha(blobs[p]),
        np=SimpleNamespace(memmap=array),
    )
    packet = data.Bundle.__new__(data.Bundle)
    load(packet, path)
    check(
        type(packet.rows) is list
        and all("slot" not in row for row in packet.rows)
        and dict(Counter(r["task"] for r in packet.rows)) == info["tasks"]
        and not packet.x.flags.writeable,
        "invalid packet rows",
    )
    packet.rows = _Rows(tuple(json.dumps(row, separators=(",", ":")) for row in packet.rows))
    packet.info = MappingProxyType({**info, "tasks": MappingProxyType(info["tasks"])})
    return packet, actual


@dataclass(frozen=True, init=False)
class Packets:
    """Training-only reader for one registered 120-update profile, local to a single rank."""

    root: Path
    width: int
    releases: MappingProxyType
    names: tuple

    def __init__(self, root, width, releases):
        check(type(width) is int and width in m.START, "unsupported width")
        start = m.START[width]
        names = tuple(
            k
            for k, (p, w, b, _) in _LAYOUT.items()
            if start < p <= start + 120 and w == width and b == 16
        )
        check(names and _LAYOUT[names[0]][0] == start + 1, "incompatible stage")
        object.__setattr__(self, "root", Path(root))
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "releases", MappingProxyType(_inventory(releases)))
        object.__setattr__(self, "names", names)

    def __call__(self, name):
        check(type(name) is str and name in self.names, "packet outside this profile")
        _, width, batch, size = _LAYOUT[name]
        return _packet(self.root / name, self.releases[name], width, batch * size)

    def prepare(self):
        """Independently derive a private schedule and its digest before freezing the plan."""
        sequence = []
        end = m.START[self.width] + 120
        for name in self.names:
            packet, actual = self(name)
            start, _, batch, size = _LAYOUT[name]
            for step in range(start, min(end + 1, start + size)):
                begin = replay.ROWS[step - 1]
                at = obs.Address.reviewed(packet, self.releases, step=step, begin=begin)
                check(
                    at.release == actual and at.fields()[1] == replay.TOKENS[step], "address drift"
                )
                portion = packet.rows[begin : begin + batch]
                Batch.from_rows(portion, self.width)
                evidence(portion, self.width, {})
                sequence.append((at, [obs.expected(packet, at, rank) for rank in range(m.WORLD)]))
            del packet
        return sequence, obs.sampler(sequence)
