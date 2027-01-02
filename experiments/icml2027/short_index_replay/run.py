"""Reproduce the frozen 524K result using only compact postings checked in lockstep."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from confirmation_training.binding import bind
import short_index

from . import CXX, HERE, PINS, RESULT, digest, encode, payload, record, require, source
from .trace import packed


def confirm(name, recovered, old, build, counts):
    data = encode(recovered)
    require(sha256(data).hexdigest()==RESULT[name] and data==payload(HERE.parent/name/"result.json"),
            "changed parent replay")
    receipt = record(name, old, build)
    measured = {k:dict(v) for k,v in counts.items()}
    require(measured==receipt["streams"], "inconsistent work or support")
    return dict(receipt, streams=measured)


def replay(name, compute, **paths):
    old = source(name)
    compiler = which("g++")
    require(short_index.CXX==CXX and compiler, "unexpected build flags or missing compiler")
    labels = ("intact","exchange") if name=="backoff_state" else ("shared",)
    counts = {k:Counter() for k in labels}
    with TemporaryDirectory(prefix="checked-short-") as folder:
        with short_index.built(parent=folder) as lib:
            binary, = Path(folder).glob("short-*/postings.so")
            build = dict(compiler=digest(Path(compiler).resolve()),library=digest(binary))
            recovered = compute(lib, counts, **paths)
    return confirm(name,recovered,old,build,counts)


def compute(lib, counts, **paths):
    from backoff_state import run as frozen, analysis

    score = bind(analysis.score, lookup=packed(lib,counts))
    view = SimpleNamespace(score=score, summarize=analysis.summarize)
    return bind(frozen.run, analysis=view)(**paths)


def run(**kwargs):
    require(all(kwargs.get(k)==v for k,v in PINS.items()), "unregistered source pins")
    return replay("backoff_state", compute, **kwargs)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "private", "first", "second"):
        parser.add_argument("--"+name, type=Path, required=True)
    for k in PINS:
        parser.add_argument("--"+k, required=True)
    print(encode(run(**vars(parser.parse_args()))).decode(), end="")
