"""Fixed-cost comparison on identical lexical input and matched generated targets."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import astuple
import gc
import math
from pathlib import Path
from itertools import islice
from statistics import median
import sys
import time

from restart_audit import check, digest, file_hash, read

HERE = Path(__file__).resolve().parent
PREFIX = 65280
ACCEPT = 64
CONFIG = {"A": (16128, 1), "B": (16128, 2), "C": (65280, 1), "D": (65280, 2)}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
DESIGN = "0167de24ea63013d9716b005f998c42dc34145aa9d4dc9cae55d15756607eccc"
READER = "95977e83a18bb6ea92c96c629288bceaa0b1de72e97399fc92deec252783bc50"
PROOF = "ddbd3ecf69c22b9edf756d4f68250c044873e943ddbbfec9867e3bbb4dd51481"


def balanced(orders):
    names = set(CONFIG)
    check(
        len(orders) == 4
        and all(len(r) == 4 and set(r) == names for r in orders)
        and all(set(t) == names for t in zip(*orders, strict=True)),
        "unbalanced treatment order",
    )
    seen = Counter((a, b) for t in orders for a, b in zip(t, t[1:]))
    check(
        all(seen[a, b] == 1 for a in names for b in names if a != b),
        "unbalanced predecessor order",
    )


class Local:
    """Independent absolute (lexical) and relative (neural) cursors."""

    def __init__(self, base, window):
        check(
            base.position == 0 and window in (16128, 65280), "incorrect neural window"
        )
        self.base = base
        self.vocab = base.vocab
        self.window = window
        self.before = 0

    @property
    def position(self):
        return self.before + self.base.position

    def prefill(self, ids):
        it = iter(ids)
        check(self.position == 0, "unexpected warm reader")
        self.before = sum(1 for _ in islice(it, PREFIX - self.window))
        self.base.prefill(it)
        check(
            self.base.position == self.window and self.position == PREFIX,
            "incomplete visible prefix",
        )

    def emit(self):
        return self.base.emit()

    def append(self, token):
        self.base.append(token)


@contextmanager
def calls(net, n):
    check(n in (1, 2) and not net.training, "wrong mode")
    count = {"reader": 0, "query": 0}

    def control(module, args):
        check(len(args) == 8 and args[-1] is None, "expected a native unmodified call")
        count["reader"] += 1
        return args[:-1] + (n,)

    def instrument(module, inputs, result):
        count["query"] += 1

    h1 = net.refiner.register_forward_pre_hook(control)
    h2 = net.refiner.query.register_forward_hook(instrument)
    try:
        yield count
    finally:
        h2.remove()
        h1.remove()


def fixture():
    import numpy as np

    v = np.random.Generator(np.random.PCG64(42)).integers(16, 8192, size=PREFIX)
    v[-16:] = v[32:48]
    return v.tolist(), v[48:112].tolist()


def stamp():
    return time.process_time_ns(), time.perf_counter_ns()


def durations(t):
    a, b, c, d = t
    check(0 < a < b < c < d, "clock order")
    return [b - a, c - b, d - c]


def fields(z):
    check(len(z) == 3 and all(type(t) is int and t > 0 for t in z), "invalid time")
    a, b, c = z
    return dict(
        prefill=a, first=b, first_including_prefill=a + b, next63=c, total=sum(z)
    )


def trial(net, key, prefix, suffix):
    from dual_greedy import Session
    from dual_greedy.f2 import F2

    width, n = CONFIG[key]
    gc.collect()
    with calls(net, n) as totals:
        start = stamp()
        session = Session(Local(F2(net), width), prefix, horizon=65536)
        ready = stamp()
        pre = totals.copy()
        iterator = session.teacher_forced(suffix)
        first = next(iterator)
        generated = stamp()
        rest = list(iterator)
        end = stamp()
    check(
        totals["reader"] - pre["reader"] == 2
        and pre["query"] == n * pre["reader"]
        and totals["query"] == totals["reader"] * n,
        "incorrect query execution",
    )
    cpu, wall = [durations(t) for t in zip(start, ready, generated, end, strict=True)]
    rows = [first] + rest
    check(
        session.index.position == PREFIX + ACCEPT
        and session.reader.base.position == width + ACCEPT
        and [r.id for r in rows] == suffix
        and [r.position for r in rows] == list(range(PREFIX, PREFIX + ACCEPT))
        and all(r.lexical for r in rows),
        "misaligned visible history",
    )
    obs = dict(
        signature=digest([astuple(x) for x in rows]),
        active=sum(x.lexical for x in rows),
        posterior_nll=math.fsum(x.nll.posterior for x in rows) / ACCEPT,
        prefix=width,
        lexical=PREFIX,
        prefill_queries=pre["query"],
        decode_queries=totals["query"] - pre["query"],
        accepted=ACCEPT,
    )
    return obs, dict(cpu=cpu, wall=wall)


def summarize(observed, rows):
    balanced(ORDERS)
    check(set(observed) == set(CONFIG) and len(rows) == 4, "partial run")
    for k, (width, n) in CONFIG.items():
        x = observed[k]
        check(
            x["prefix"] == width
            and x["lexical"] == PREFIX
            and x["accepted"] == x["active"] == ACCEPT
            and x["decode_queries"] == 2 * n
            and x["prefill_queries"] >= 0
            and x["prefill_queries"] % n == 0
            and 0 <= x["posterior_nll"] < math.inf
            and len(x["signature"]) == 64,
            "invalid trial",
        )
    for r, order in zip(rows, ORDERS, strict=True):
        check(
            "".join(t["key"] for t in r) == order
            and all(t["signature"] == observed[t["key"]]["signature"] for t in r),
            "timing or replay drift",
        )

    def brief(x):
        return dict(median=median(x), minimum=min(x), maximum=max(x))

    out = {}
    for clock in ("cpu", "wall"):
        groups = {
            k: [fields(t[clock]) for r in rows for t in r if t["key"] == k]
            for k in CONFIG
        }
        pairs = {}
        for a, b in ("DA", "CA", "DB", "BA", "DC"):
            ratios = {}
            for name in groups[a][0]:
                values = [
                    u[name] / v[name] for u, v in zip(groups[a], groups[b], strict=True)
                ]
                ratios[name] = dict(**brief(values), values=values)
            pairs[a + "_over_" + b] = ratios
        out[clock] = dict(
            pairs=pairs,
            nanoseconds={
                k: {name: brief([t[name] for t in g]) for name in g[0]}
                for k, g in groups.items()
            },
        )
    return out


def collect(root):
    from decoder_checks import run
    import torch
    import numpy as np

    check(
        file_hash(HERE / "DESIGN.md") == DESIGN
        and file_hash(HERE.parent / "decoder_checks/run.py") == READER,
        "changed plan",
    )
    proof = read(HERE.parent / "decoder_checks/trained-8954.json", PROOF)
    check(
        proof["passed"] and proof["checkpoint"] == run.CK and proof["step"] == 8954,
        "unverified model",
    )
    balanced(ORDERS)
    x, y = fixture()
    net = run.model_for(root)
    fingerprints = {}
    measured = []
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for i, order in enumerate(("ABCD", *ORDERS)):
            batch = []
            for k in order:
                z, clocks = trial(net, k, x, y)
                if i == 0:
                    fingerprints[k] = z
                else:
                    check(z == fingerprints[k], "unstable decisions")
                    batch.append(dict(key=k, signature=z["signature"], **clocks))
                print(i, k, "checked", file=sys.stderr, flush=True)
            if i:
                measured.append(batch)
    return dict(
        measured=measured,
        observed=fingerprints,
        report=summarize(fingerprints, measured),
        code=file_hash(Path(__file__)),
        fixture=digest([x, y]),
        checkpoint=run.CK,
        design=DESIGN,
        verification=PROOF,
        device="cpu",
        split="synthetic",
        batch=1,
        seed=42,
        threads=1,
        numpy=np.__version__,
        torch=str(torch.__version__),
        python=sys.version.split()[0],
        cpu_capability=torch.backends.cpu.get_cpu_capability(),
    )
