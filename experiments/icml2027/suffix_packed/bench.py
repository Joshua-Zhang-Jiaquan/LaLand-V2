"""One paired bench run, limited to generated streams on a single Linux CPU."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

from suffix_native.build import CXX
from . import HERE

DESIGN = "f18b1f74c55bf02f8fea8c3259e1fbf8c926a9ad44d5e37398d46cfb6ed3f76d"
NATIVE = HERE.parent / "suffix_native"
PINS = {
    "index.hpp": "802c81eaeca883f4b5a079dc8aa1c17f0bce1c9dc4a94f8e3765a095e2941fbf",
    "benchmark.cpp": "4d88846b4ef450cac9eb20e5a169bc867beb70e3a18d2e2c7d29bc0ffde05f68",
    "build.py": "09c66861e7209aaafd9cac39b058d46f0e520605e76c4e49b305fcbcfc5e1780",
    "result.json": "c653bf44ba03d365062b646dc1193db99148d520da8bc9a600b09023c1957fa9",
}
WIDTHS = (4096, 16384, 65536, 131072, 262144, 524288)
STREAMS = ("uniform", "doubled", "cyclic")
CASES = [(w, s) for w in WIDTHS for s in STREAMS]
NAMES = ("native", "packed")
LIMIT = 384 << 20
COLUMNS = ["fill_elapsed_ns", "fill_cpu_ns", "online_elapsed_ns", "online_cpu_ns"]


def check(test):
    if not test:
        raise ValueError("invalid continuation timing evidence")


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    check({k: pin(NATIVE / k) for k in PINS} == PINS)
    local = {
        p: pin(HERE / p)
        for p in ("DESIGN.md", "index.hpp", "__init__.py", "measure.cpp", "bench.py")
    }
    check(local["DESIGN.md"] == DESIGN)
    return dict(packed=local, native=PINS)


def fixture(directory):
    """Rebuild from the exact existing stream, fingerprint and timing functions."""
    sources()
    s = (NATIVE / "benchmark.cpp").read_text()
    body = s[s.index("using Word =") : s.index("Word bytes(")]
    check("#" not in body and "generated(" in body and "struct Digest" in body)
    (directory / "native_fixture.hpp").write_text(body)


def build(directory):
    fixture(directory)
    out = directory / "measurement"
    subprocess.run([*CXX, "-I", directory, HERE / "measure.cpp", "-o", out], check=True)
    return out


def fixed():
    return dict(
        version=1,
        synthetic=True,
        source=sources(),
        flags=list(CXX),
        array_bytes_per_position=[28, 8],
        object_bytes=[40, 24],
        paths=list(NAMES),
        columns=COLUMNS,
        address_space=LIMIT,
        threads=1,
        warmups=1,
        pairs=8,
    )


def clean(x):
    return json.dumps(x, sort_keys=True, allow_nan=False)


def read_case(binary, width, stream):
    raw = subprocess.check_output([binary, str(width), stream], text=True).splitlines()
    check(len(raw) == 18)
    pairs = []
    matches = set()
    for i in range(9):
        samples = []
        for j in range(2):
            idx, name, *numbers = raw[2 * i + j].split()
            check(int(idx) == i and name == NAMES[(i + j) % 2] and len(numbers) == 7)
            samples.append([int(x) for x in numbers[:4]])
            matches.add(tuple(int(x) for x in numbers[4:]))
        pairs.append(samples)
    check(len(matches) == 1)
    active, hits, fingerprint = matches.pop()
    return dict(
        horizon=width,
        stream=stream,
        steps=max(width, 65536),
        comparisons=width + max(width, 65536) + 1,
        active=active,
        candidates=hits,
        fingerprint=str(fingerprint),
        pairs=pairs,
    )


def verify(data):
    meta = fixed()
    check(
        type(data) is dict
        and set(data) == set(meta) | {"cpu", "processor", "compiler", "nice", "cases"}
    )
    check(clean(meta) == clean({k: data[k] for k in meta}))
    check(
        type(data["cpu"]) is int
        and data["cpu"] >= 0
        and type(data["nice"]) is int
        and 0 <= data["nice"] <= 19
    )
    check(
        all(
            type(data[k]) is str and 0 < len(data[k]) < 200 and data[k].isprintable()
            for k in ("processor", "compiler")
        )
    )
    old = {
        (x["horizon"], x["pattern"]): x
        for x in json.loads((NATIVE / "result.json").read_bytes())["rows"]
    }
    check(type(data["cases"]) is list and len(data["cases"]) == len(CASES))
    for case, (width, stream) in zip(data["cases"], CASES, strict=True):
        check(
            set(case)
            == {
                "horizon",
                "stream",
                "steps",
                "comparisons",
                "active",
                "candidates",
                "fingerprint",
                "pairs",
            }
        )
        steps = max(65536, width)
        check(
            all(
                type(case[k]) is int
                for k in ("horizon", "steps", "active", "candidates", "comparisons")
            )
        )
        check(
            (case["horizon"], case["stream"], case["steps"], case["comparisons"])
            == (width, stream, steps, width + steps + 1)
        )
        # Every key is new on the registered uniform draws. Doubled groups
        # yield one hit on the last 28 IDs and on the following boundary.
        active = (
            steps
            * (0 if stream == "uniform" else 29 if stream == "doubled" else 64)
            // 64
        )
        check(
            case["active"] == active
            and case["candidates"] == active * (4 if stream == "cyclic" else 1)
        )
        fingerprint = case["fingerprint"]
        check(
            type(fingerprint) is str
            and fingerprint == str(int(fingerprint))
            and 0 <= int(fingerprint) < 2**64
        )
        prior = old.get((width, stream))
        if prior is not None:
            check(
                (case["active"], case["candidates"], fingerprint)
                == (prior["active"], prior["candidates"], prior["checksum"])
            )
        pairs = case["pairs"]
        check(type(pairs) is list and len(pairs) == 9)
        for pair in pairs:
            check(type(pair) is list and len(pair) == 2)
            for trial in pair:
                check(
                    type(trial) is list
                    and len(trial) == 4
                    and all(type(n) is int and n > 0 for n in trial)
                )
    return data


def run():
    processor = next(
        q.split(":", 1)[1].strip()
        for q in Path("/proc/cpuinfo").read_text().splitlines()
        if q.startswith("model name")
    )
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    if resource.getrlimit(resource.RLIMIT_AS)[0] not in (-1, LIMIT):
        check(resource.getrlimit(resource.RLIMIT_AS)[0] > LIMIT)
    resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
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
    with TemporaryDirectory() as folder:
        binary = build(Path(folder))
        for width, stream in CASES:
            data["cases"].append(read_case(binary, width, stream))
            print(width, stream, "checked", file=sys.stderr, flush=True)
    return verify(data)


def read(path, expected):
    def unambiguous(entries):
        item = dict(entries)
        check(len(item) == len(entries))
        return item

    raw = Path(path).read_bytes()
    check(len(raw) <= 250000 and sha256(raw).hexdigest() == expected)
    return verify(json.loads(raw, object_pairs_hook=unambiguous))


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--verify", nargs=2, metavar=("FILE", "SHA256"))
    args = parser.parse_args()
    if args.verify is None:
        print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
    else:
        data = read(*args.verify)
        print(len(data["cases"]), "paired settings checked")
