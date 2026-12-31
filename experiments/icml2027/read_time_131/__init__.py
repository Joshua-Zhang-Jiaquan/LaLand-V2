"""Static separation of the retained neural prefix from the lexical horizon."""

from pathlib import Path

from confirmation_training.binding import bind
from dual_greedy import Session as Original, _id
from reader_cost import ORDERS, ACCEPT, balanced, check, digest, file_hash, read
import reader_cost as prior
from reader_cost import verify
from suffix_cache.index import Index

HERE = Path(__file__).resolve().parent
WIDTH = 131072
PREFIX = WIDTH - 256
SHORT = 65536 - 256
CONFIG = {"A": (SHORT, 1), "B": (SHORT, 2), "C": (PREFIX, 1), "D": (PREFIX, 2)}
DESIGN = "f343bfa2ab444f34a0184679f1c3eaaf7b886f3f4edf09020b002a65364017e1"
BOUNDARY = "fe1771534cf94e7030c0ba689aabf164f032f64ac141c31b52cd8e2673f95ae2"
CHECKPOINT = "ba1eb7542e93fc1c733c9361c4ef60c10152446636797337b5f8be1c76b33115"
FILES = {
    "reader_cost/__init__.py": "429fb83f95e3e5a98a67845c5fccf3cf1211d2c866fd0fef7bbcab057a752de7",
    "reader_cost/verify.py": "04ebe367acfac7d4051832736a2299626a7b0fd4d3f1c6e00344e0e00558692f",
    "dual_greedy/__init__.py": "2dc1e0c04272dc2d06bae488abf280dec0cb2fa32b93af46472f39834db213dd",
    "dual_greedy/f2.py": "af9e0f3270b2992028818ae7dfbd71bfaddceca63db9c5fee3b03256b080cdd3",
    "suffix_cache/index.py": "97427656f56a8060c6edc73c964f3dcbaea15034cece4e2f04131d28394c5448",
}

# Bind private copies. Neither the earlier decoder nor its measurements change.
fixture = bind(prior.fixture, PREFIX=PREFIX)
summarize = bind(prior.summarize, CONFIG=CONFIG, PREFIX=PREFIX)
proof = bind(verify.proof, CONFIG=CONFIG, PREFIX=PREFIX, summarize=summarize)


def validate():
    balanced(ORDERS)
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "timing design changed")
    for name, sha in FILES.items():
        check(file_hash(HERE.parent / name) == sha, "historical implementation changed")
    b = read(HERE.parent / "boundary_snapshot/evidence/F2-11394.json", BOUNDARY)
    check(
        b["arm"] == "F2"
        and b["seed"] == 42
        and b["width"] == WIDTH
        and b["step"] == 11394
        and b["reported_gate"] is True
        and b["checkpoint"] == CHECKPOINT,
        "wrong model or gate",
    )


class QueryView:
    """Pass a per-call round count inside prepare, without altering model flags."""

    def __init__(self, net, n):
        check(type(n) is int and n in (1, 2), "invalid query count")
        self._net = net
        self.n = n

    def __getattr__(self, key):
        return getattr(self._net, key)

    def prepare(self, *args, **kwargs):
        check(len(args) <= 6 and "diagnostics" not in kwargs, "unexpected intervention")
        return self._net.prepare(*args, diagnostics={"rounds": self.n}, **kwargs)

    def commit(self, *args, **kwargs):
        check(len(args) <= 3 and "diagnostics" not in kwargs, "unexpected intervention")
        return self._net.commit(*args, diagnostics={"rounds": self.n}, **kwargs)


class Offset:
    """Translate the neural reader position to an absolute position for the index."""

    def __init__(self, base, before):
        self.base = base
        self.before = before
        self.vocab = base.vocab

    @property
    def position(self):
        return self.before + self.base.position

    def emit(self):
        return self.base.emit()

    def append(self, token):
        self.base.append(token)


class Session(Original):
    """One fresh tracked 130,816-token prefix. Retain every ID in the sparse index."""

    def __init__(self, net, ids, key):
        from dual_greedy.f2 import F2

        check(type(key) is str and key in CONFIG, "unknown treatment")
        width, self.n = CONFIG[key]
        check(len(ids) == PREFIX, "expected the full lexical prefix")
        reader = F2(net)
        reader.net = QueryView(net, self.n)
        self.reader = Offset(reader, PREFIX - width)
        self.index = Index(WIDTH)
        self.count = 0
        self.odds = 0.0
        self.rule = "posterior"

        def visible():
            for j, raw in enumerate(ids):
                check(j < PREFIX, "too many input IDs")
                value = _id(raw, reader.vocab)
                self.index.append(value)
                if j >= PREFIX - width:
                    yield value

        reader.prefill(visible())
        check(
            reader.position == width
            and self.reader.position == self.index.position == PREFIX,
            "incomplete prefill",
        )

    def _step(self, forced):
        check(self.count < 256, "request exhausted")
        return super()._step(forced)


def verify_fixture(x, y):
    """On every decision all literal matches must point to the intended early ID."""
    import numpy as np
    from suffix_cache import oracle

    check(len(x) == PREFIX and len(y) == ACCEPT, "bad fixture")
    v = np.array(x + y, dtype=np.int64)
    index = Index(WIDTH)
    for i, t in enumerate(x + y):
        if i >= PREFIX:
            row = index.lookup()
            check(row == oracle._scan(v[:i]), "visible-only scan disagrees")
            check(
                len(row) == 1
                and row[0] == (48 + i - PREFIX, t, 16)
                and i - row[0][0] > 65536,
                "non-remote match",
            )
        index.append(t)
    return digest([x, y])


def verify_record(record):
    validate()
    check(
        record["version"] == "read-time-131-v1"
        and record["design"] == DESIGN
        and record["checkpoint"] == CHECKPOINT
        and record["boundary"] == BOUNDARY
        and record["seed"] == 42
        and record["step"] == 11394
        and record["fixture"] == digest(list(fixture()))
        and record["code"] == [file_hash(HERE / p) for p in ("__init__.py", "run.py")]
        and record["sources"] == FILES,
        "timing provenance",
    )
    return proof(record)
