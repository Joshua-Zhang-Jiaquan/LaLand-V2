"""Reduce the retained native control and both trained heads, without any weights in public."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum
from pathlib import Path

from scattered_values import inventory, panel
from soft_pairs import summary as core
from soft_pairs.preset import encode, need, pin
from .config import CONTROL, DESIGN, EXPECTED, INITIAL, PARAMETERS, STUDIES, VIEWS, conditions, protocol

NATIVE = "1043c7281ae8501086d1724ca424362fc53230bacd79ceaf5c4f3230952874af"
VERSION = "retrieved-quadratics-v1"
SOURCE = "6ddf6f9ebdd399dd52aedc95503077ca42c4c42c142a9adceb6b8c2892db0917"
EXTRA = ("quadratic_read/layer.py", "quadratic_read/__init__.py", "quadratic_trial/config.py",
         "quadratic_trial/run.py", "soft_pairs/summary.py", "confirmation_training/binding.py")
SPEC = dict(version=VERSION, source=SOURCE, design=DESIGN, native=NATIVE, panel=EXPECTED,
            seed=42, arm="P2", primary="split", generated=True, credit_hours=0,
            resampling=dict(draws=10000, unit="layout", rng="PCG64", seed=42))


def original():
    root = Path(__file__).resolve().parents[1]
    core.sources()
    buf = "".join(f"{sha256((root/k).read_bytes()).hexdigest()}  {k}\n" for k in EXTRA)
    need(sha256(buf.encode()).hexdigest() == SOURCE, "different layer or training code")
    raw = (root / "soft_pairs/result.json").read_bytes()
    need(sha256(raw).hexdigest() == NATIVE, "changed native results")
    return json.loads(raw)


def fitted(state, arm, branch):
    if branch == "native":
        return core._fit(state, arm, branch)
    core.fields(state, ("recipe", "start", "end", "training", "parameters", "extra", "weights"))
    need(encode(state["recipe"]) == encode(protocol(arm, branch)), "wrong trained reader")
    need(type(state["parameters"]) is type(state["extra"]) is int
         and state["parameters"] == 58851 + PARAMETERS and state["extra"] == PARAMETERS,
         "unexpected parameter count")
    info = {k: state[k] for k in ("start", "end", "weights", "parameters", "extra")}
    need(all(pin(info[k]) for k in ("start", "end", "weights")) and
         len({info["start"], info["end"], INITIAL}) == 3, "missing fitted state")
    obs = state["training"]
    core.fields(obs, ("losses", "misses", "norms"))
    losses = core.sequence(obs["losses"], 192)
    norms = core.sequence(obs["norms"], 192)
    need(type(obs["misses"]) is int and 0 <= obs["misses"] <= 768
         and all(core.finite32(x) >= 0 for x in losses+norms), "invalid trace")
    return dict(info, updates=192, misses=obs["misses"], clipped=sum(g > 1 for g in norms),
                mean_nll_32=[fsum(losses[i:i+32])/32 for i in range(0,192,32)])


def decision(views):
    pairs = views["split"]["versus_distance"]
    lower = all(pairs[k]["ci95"][0] > 0 for k in STUDIES[:2])
    complete = all(pairs[k]["extra_complete"] > 0 for k in STUDIES[:2])
    return dict(positive_lower_bounds=lower, more_complete=complete, passed=lower and complete)


def reduce_cells(data):
    interval = core._bootstrap()
    views = {}
    controls = {}
    for v in VIEWS:
        scores = {k: data[k][v, "intact"] for k in STUDIES}
        comparisons = {k: core.compare(scores[k], scores["distance"], interval)
                       for k in STUDIES[:2]}
        views[v] = dict(scores={k: scores[k][0] for k in STUDIES}, versus_distance=comparisons)
    for k, runs in data.items():
        controls[k] = {
            kind: dict(score=obs[0], minus_intact=core.compare(obs, runs["split", "intact"], interval))
            for (view, kind), obs in runs.items() if kind != "intact"
        }
    return dict(views=views, fixed=controls, test=decision(views))


def aggregate(paths, pins):
    from confirmation_training.binding import bind
    original()
    need(len(paths) == len(pins) == len(set(pins)) == 3 and pins[0] == CONTROL
         and all(pin(h) for h in pins), "three ordered runs including the original")
    need(inventory() == EXPECTED, "wrong panel")
    expected = {v: [[t.q.digest() for t in panel(i,v)] for i in range(12)] for v in VIEWS}
    hits, first, fits, cells = {}, {}, {}, {}
    student = bind(core._student, ROSTER={k: ("P2", k) for k in STUDIES},
                   conditions=conditions, _fit=fitted)
    for k, path, digest in zip(STUDIES, paths, pins, strict=True):
        fits[k], cells[k] = student(Path(path), k, digest, expected, hits, first)
    need(len(hits) == 240, "incomplete panel")
    return dict(SPEC, fits=fits, **reduce_cells(cells))


if __name__ == "__main__":
    ap = ArgumentParser(allow_abbrev=False)
    ap.add_argument("--inputs", required=True, nargs=3)
    ap.add_argument("--sha256", required=True, nargs=3)
    args = ap.parse_args()
    print(json.dumps(aggregate(args.inputs, args.sha256), indent=2, sort_keys=True, allow_nan=False))
