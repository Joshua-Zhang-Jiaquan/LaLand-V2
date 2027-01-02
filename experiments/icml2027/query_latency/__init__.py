"""Frozen one-query and two-query serial requests on the ordinary F2 panel."""

from hashlib import sha256
from pathlib import Path

import calibrated_latency as prior
from calibrated_latency import BLOCKS, PROMPT, STEPS, TIMES, check, pin, read, wire

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = "349fa4bc8d58bd305c23a9e919211ec413065049b38f65d56fb461f2b42d372e"
PLAN = "2a940bc718dcaf790c8f71f1cb92117a2564436972fa5ac9c418afbc3de4600b"
PARENT = "f38a83410cd7d5e4a52d915d94fa0e0b04edc8e3699668c1d904323cf3025d2b"
UPSTREAM = "7a9815bc0873408df57ae121e62bead27db28fc5653c3e70f5b1d0547b9fa425"
EXTRA = (
    "read_time_131/__init__.py", "reader_cost/verify.py", "first_read/score.py",
    "architecture/network.py", "architecture/routing.py", "architecture/lexical.py",
    "architecture/decoder.py", "architecture/copy_read.py", "cycle_two/model.py",
    "cycle_two/reader.py", "cycle_three/model.py", "cycle_three/alignment.py",
    "cycle_four/model.py", "cycle_four/reader.py", "iterative/reader.py",
    "historical_reader/assets/review.py", "../hl-block200/model.py", "../hl-block200/data.py",
)
PATHS = ("N4q1", "N4q2", "C16q1", "C16q2")
NEURAL = 3840


def schedule():
    labels = dict(zip(prior.PATHS, PATHS, strict=True))
    for domain, slot, index, order in prior.schedule():
        yield domain, slot, index, tuple(labels[p] for p in order)


def tree(files):
    manifest = {}
    for path in files:
        check(path.is_file() and not path.is_symlink(), "missing or redirected source")
        manifest[str(path.relative_to(ROOT))] = sha256(path.read_bytes()).hexdigest()
    return sha256(wire(manifest)).hexdigest()


def parent():
    return read(ROOT / "calibrated_latency/result.json", PARENT)


def header():
    check(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == PLAN, "changed design")
    base = prior.header()
    archived = parent()
    check(wire({k: archived[k] for k in base}) == wire(base)
          and tree(ROOT / path for path in EXTRA) == UPSTREAM, "changed upstream")
    return dict(base, version="query-latency-v1", plan=PLAN, parent=PARENT, base=BASE,
                upstream=UPSTREAM, inherited=base["code"], terms=prior.TERMS,
                code=tree(HERE.glob("*.py")), paths=list(PATHS), accepted=STEPS,
                neural=NEURAL, index_prefix=PROMPT, queries_per_request=[2, 4, 2, 4])
