"""One-line delayed-filtering ablation, compiler and aggregate verification."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import resource
import sys
import json
import subprocess
from hashlib import sha256
from argparse import ArgumentParser

from .bench import (
    pin,
    check,
    clean,
    CXX,
    HERE,
    NATIVE,
    read,
    verify as timing_check,
    WIDTHS,
    CASES,
    LIMIT,
    fixed,
    fixture,
    read_case,
)

PRIOR = "a275dc9aa72f62304911d26f06f99a1af07f09c8276139a0072adac11c67489a"
PLAN = "19b8deff2a60cbd988d7a899d4008d1c5dfa9ade83c460312c90c9f43b8c3aa9"
EXPECTED = "206ae328441e01cb52922fb21e9e8469930a3d14c8df0103b8d8f24a6e0db3c6"
REMOVE = b"                trim(distance, hash, key);\n"


def change(body, before, after):
    check(body.count(before) == 1)
    return body.replace(before, after)


def source(delayed=True):
    check(type(delayed) is bool)
    read(HERE / "eager.json", PRIOR)
    check(pin(HERE / "DELAYED.md") == PLAN)
    check(
        pin(HERE / "binding.cpp")
        == "2bda52366f62fb545a0a3fe2d49d66484ccf333d353278708c78d5d9a6394f9c"
    )
    original = (HERE / "index.hpp").read_bytes()
    derived = change(original, REMOVE, b"")
    check(sha256(derived).hexdigest() == EXPECTED)
    return derived if delayed else original


def materialize(directory, *, delayed=True, probe=False):
    home = Path(directory)
    packed, base = home / "suffix_packed", home / "suffix_native"
    packed.mkdir()
    base.mkdir()
    new = source(delayed)
    ref = (NATIVE / "index.hpp").read_bytes()
    if probe:
        # Instrument ONLY untimed reads of a bucket. Both counters reset immediately
        # before lookup. Native's locate() does not count older same-key postings.
        ref = b"#include <cstdint>\nstatic std::uint64_t visits = 0;\n" + change(
            ref, b"key_at(current) != key", b"(++visits, key_at(current)) != key"
        )
        new = change(
            new,
            b"return ((words_[slot] ^ hash)",
            b"++visits; return ((words_[slot] ^ hash)",
        )
    (base / "index.hpp").write_bytes(ref)
    (packed / "index.hpp").write_bytes(new)
    return packed


def binding(directory, *, collisions=False):
    """Build the delayed variant. API identical to suffix_packed.binding."""
    check(type(collisions) is bool)
    directory = Path(directory)
    home = directory / ("one" if collisions else "normal")
    home.mkdir()
    target = materialize(home)
    unit = target / "binding.cpp"
    unit.write_bytes((HERE / unit.name).read_bytes())
    out = home / "delayed.so"
    options = ["-DSUFFIX_FORCE_COLLISIONS"] if collisions else []
    subprocess.run([*CXX, *options, "-fPIC", "-shared", unit, "-o", out], check=True)
    return out


def probe(delayed, *, sanitize=False):
    with TemporaryDirectory() as directory:
        home = materialize(directory, delayed=delayed, probe=True)
        unit = home / "probe.cpp"
        unit.write_bytes((HERE / unit.name).read_bytes())
        binary = home / "probe"
        options = (
            ["-O1", "-fsanitize=undefined,bounds", "-fno-sanitize-recover=all"]
            if sanitize
            else []
        )
        subprocess.run([*CXX, *options, unit, "-o", binary], check=True)
        out = subprocess.check_output([binary], text=True)
    return [[int(q) for q in line.split()] for line in out.splitlines()]


def expected(delayed):
    rows = []
    for h in WIDTHS:
        rows.extend(
            [
                [h, 0, 1, 4],
                [h, 0, 4, 4],
                [h, 1, 4, 0],
                [h, 1, h - 4 if delayed else 7, 0],
            ]
        )
    return rows


def metadata():
    source()
    return dict(
        delayed_header=EXPECTED,
        parent=PRIOR,
        plan=PLAN,
        runner=pin(Path(__file__)),
        counts=pin(HERE / "probe.cpp"),
        abi=pin(HERE / "binding.cpp"),
        visits=dict(eager=expected(False), delayed=expected(True)),
    )


def verify(record):
    check(set(record) == {"provenance", "timing"})
    check(clean(record["provenance"]) == clean(metadata()))
    data = timing_check(record["timing"])
    prior = read(HERE / "eager.json", PRIOR)
    for name in ("cpu", "processor", "compiler", "nice"):
        check(data[name] == prior[name])
    for a, b in zip(data["cases"], prior["cases"], strict=True):
        check(
            clean({k: v for k, v in a.items() if k != "pairs"})
            == clean({k: v for k, v in b.items() if k != "pairs"})
        )
    return record


def run():
    prior = read(HERE / "eager.json", PRIOR)
    processor = next(
        q.split(":", 1)[1].strip()
        for q in Path("/proc/cpuinfo").read_text().splitlines()
        if q.startswith("model name")
    )
    core = prior["cpu"]
    check(core in os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    check(soft == -1 or soft >= LIMIT)
    resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
    for flag in (False, True):
        check(probe(flag) == expected(flag))
    meta = metadata()
    data = dict(
        **fixed(),
        cpu=core,
        processor=processor,
        compiler=subprocess.check_output([CXX[0], "--version"], text=True).splitlines()[
            0
        ],
        nice=os.getpriority(os.PRIO_PROCESS, 0),
        cases=[],
    )
    check(data["nice"] == prior["nice"])
    with TemporaryDirectory() as folder:
        home = materialize(folder)
        unit = home / "measure.cpp"
        unit.write_bytes((HERE / unit.name).read_bytes())
        fixture(home)
        binary = home / "timing"
        subprocess.run([*CXX, unit, "-o", binary], check=True)
        for width, stream in CASES:
            data["cases"].append(read_case(binary, width, stream))
            print(width, stream, "checked", file=sys.stderr, flush=True)
    return verify(dict(provenance=meta, timing=data))


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--bounds", action="store_true")
    args = cli.parse_args()
    if args.bounds:
        for flag in (False, True):
            check(probe(flag, sanitize=True) == expected(flag))
        print("Eager and delayed direct scans, limits and counted visits passed")
    else:
        print(json.dumps(run(), sort_keys=True, allow_nan=False, indent=2))
