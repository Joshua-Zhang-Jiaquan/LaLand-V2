"""Check six private completed runs and retain only aggregate scores and commitments."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from struct import pack, unpack

from pair_access.stats import summarize
from scattered_values import inventory, panel

from .preset import (BRANCHES, STUDENTS, DESIGN, EXPECTED, INITIAL, LIMIT, VIEWS,
                     conditions, encode, need, pin, protocol)

ROSTER = {f"{s}-{b}": (s, b) for s in STUDENTS for b in BRANCHES}
PAIRS = ([(f"{s}-{b}", f"{s}-joint") for s in STUDENTS for b in ("native", "marginal")]
         + [(f"P1-{b}", f"P2-{b}") for b in BRANCHES])
VERSION = "soft-pairs-v1"
SOURCE = "2fcf6c9cf62d7306cf81d0cb533af29a600383f223310a9f4e7fc032b235ba77"
FILES = (
    "soft_pairs/layer.py", "soft_pairs/preset.py", "soft_pairs/run.py",
    "equality_probe/run.py", "equality_probe/design.py", "equality_probe/binding.py",
    "scattered_values/__init__.py", "scattered_values/audit.py",
    "pair_access/stats.py", "pair_access/lookup.py", "state_loop/model.py",
    "cycle_three/model.py", "cycle_two/model.py", "architecture/network.py",
    "architecture/decoder.py", "architecture/routing.py", "architecture/lexical.py",
)


def sources():
    root = Path(__file__).parent.parent
    manifest = "".join(f"{sha256((root/path).read_bytes()).hexdigest()}  {path}\n" for path in FILES)
    need(sha256(manifest.encode()).hexdigest() == SOURCE, "changed source snapshot")


def fields(item, names):
    need(type(item) is dict and item.keys() == set(names), "wrong fields")


def sequence(items, size):
    need(type(items) is list and len(items) == size, "wrong sample shape")
    return items


def f32(value):
    return unpack("<f", pack("<f", value))[0]


def finite32(value):
    need(type(value) is float and isfinite(value) and abs(value) <= 3.4028234663852886e38
         and value == f32(value), "expected finite FP32")
    return value


def _read(path, digest, *, binary=False):
    need(pin(digest) and path.is_file() and path.resolve() == path
         and not path.stat().st_mode & 0o077, "private file or digest")
    with path.open("rb") as f:
        if binary:
            h = sha256()
            size = 0
            while block := f.read(65536):
                size += len(block)
                h.update(block)
            need(size > 0 and h.hexdigest() == digest, "weight bytes changed")
            return
        raw = f.read(1 << 21)
    need(len(raw) < 1 << 21 and sha256(raw).hexdigest() == digest, "file digest mismatch")
    obj = json.loads(raw)
    need(encode(obj) == raw, "noncanonical record")
    return obj


def _fit(state, arm, branch):
    fields(state, ("recipe", "start", "end", "training", "parameters", "extra", "weights"))
    need(encode(state["recipe"]) == encode(protocol(arm, branch)), "wrong recipe")
    extra = 0 if branch == "native" else 1280
    need(type(state["extra"]) is type(state["parameters"]) is int and state["extra"] == extra
         and state["parameters"] == 58851+extra, "parameter count")
    need(all(pin(state[k]) for k in ("weights", "start", "end"))
         and (state["start"] == INITIAL) == (branch == "native")
         and state["start"] != state["end"], "state signatures")
    train = state["training"]
    fields(train, ("losses", "misses", "norms"))
    losses = sequence(train["losses"], 192)
    norms = sequence(train["norms"], 192)
    need(type(train["misses"]) is int and 0 <= train["misses"] <= 768
         and all(finite32(x) >= 0 for x in losses+norms), "training trace")
    info = {k: state[k] for k in ("start", "end", "weights", "parameters", "extra")}
    return dict(info, updates=192, misses=train["misses"], clipped=sum(x > 1 for x in norms),
                mean_nll_32=[fsum(losses[i:i+32])/32 for i in range(0, 192, 32)])


def _probe(obj, fit, view, kind, expected, hits):
    fields(obj, ("fit", "view", "kind", "change", "rows"))
    need((obj["fit"], obj["view"], obj["kind"]) == (fit, view, kind), "mismatched score")
    change = obj["change"]
    fields(change, ("no_memory", "permutation", "future"))
    for k, v in change.items():
        tested = kind == ("no_memory" if k == "no_memory" else "intact")
        need(0 <= finite32(v) <= (LIMIT if tested else 0), "control error")
    groups, hit_count, maximum = [], 0, 0.
    for i, layout in enumerate(sequence(obj["rows"], 12)):
        group = []
        for j, row in enumerate(sequence(layout, 4)):
            fields(row, ("digest", "logits", "hits"))
            digest = expected[i][j]
            need(row["digest"] == digest, "quartet identity or order")
            flags = tuple(sequence(row["hits"], 4))
            need(all(type(h) is bool for h in flags), "invalid retrieval flags")
            if kind == "no_memory":
                need(not any(flags), "memory still selected")
            else:
                need(flags == hits.setdefault(digest, flags), "unmatched retrieval")
            hit_count += sum(flags)
            z = sequence(row["logits"], 4)
            for vec in z:
                for x in sequence(vec, 96):
                    finite32(x)
            if kind == "no_memory":
                maximum = max(maximum, max(f32(max(c)-min(c)) for c in zip(*z)))
            group.append(z)
        groups.append(group)
    need(maximum == change["no_memory"], "memory removal discrepancy")
    row = summarize(groups, binding=True)
    values = [summarize([g], binding=True)["nll"] for g in groups]
    need(isclose(fsum(values)/12, row["nll"], abs_tol=1e-13), "layout weighting")
    return dict(row, hits=hit_count, change=change), values


def _student(root, key, receipt, expected, hits, first):
    arm, branch = ROSTER[key]
    need(root.is_dir() and root.resolve() == root and not root.stat().st_mode & 0o077,
         "private absolute run directory required")
    index = _read(root/"index.json", receipt)
    fields(index, ("fit", "files"))
    tasks = {f"{v}-{k}.json": (v, k) for v, k in conditions(arm, branch)}
    fields(index["files"], tasks)
    fit = index["fit"]
    state = _read(root/"fit.json", fit)
    info = _fit(state, arm, branch)
    _read(root/"weights.pt", state["weights"], binary=True)
    initial_loss = state["training"]["losses"][0]
    need(initial_loss == first.setdefault(arm, initial_loss), "unmatched initial loss")
    scores = {}
    for name, (view, kind) in tasks.items():
        obj = _read(root/name, index["files"][name])
        scores[view, kind] = _probe(obj, fit, view, kind, expected[view], hits)
    return dict(info, index=receipt, **index), scores


def matched(fits):
    fields(fits, ROSTER)
    starts = {x["start"] for x in fits.values()}
    need(len(starts) == 2 and INITIAL in starts and
         starts.isdisjoint(x["end"] for x in fits.values()), "unmatched initialization")
    need(all(len({x[k] for x in fits.values()}) == 6 for k in ("index", "fit", "weights", "end"))
         and len({x["misses"] for x in fits.values()}) == 1, "mismatched fits")
    need(len({h for x in fits.values() for h in x["files"].values()}) == 45, "score coverage")


def _bootstrap():
    import numpy as np

    draws = np.random.Generator(np.random.PCG64(42)).integers(0, 12, (10000, 12))

    def interval(x):
        values = np.asarray(x, dtype=np.float64)[draws].mean(axis=1)
        return np.quantile(values, [0.025, 0.975], method="linear").tolist()

    return interval


def compare(left, right, interval):
    a, x = left
    b, y = right
    delta = [u-v for u, v in zip(x, y, strict=True)]
    need(len(delta) == 12, "paired resampling unit")
    return dict(mean=fsum(delta)/12, ci95=interval(delta),
                positive=sum(v > 0 for v in delta), negative=sum(v < 0 for v in delta),
                tied=sum(v == 0 for v in delta), extra_complete=b["complete"]-a["complete"])


def reduce_panels(cells, interval):
    views, fixed, tests = {}, {}, {}
    for v in VIEWS:
        matched_cells = {key: cells[key][v, "intact"] for key in ROSTER}
        effects = {a+" minus "+b: compare(matched_cells[a], matched_cells[b], interval)
                   for a, b in PAIRS}
        views[v] = dict(scores={k: c[0] for k, c in matched_cells.items()}, paired=effects)
    for key, arms in cells.items():
        fixed[key] = {kind: dict(score=x[0], minus_intact=compare(x, arms["split", "intact"], interval))
                      for (view, kind), x in arms.items() if kind != "intact"}
    for student in STUDENTS:
        effects = [views["split"]["paired"][f"{student}-{b} minus {student}-joint"]
                   for b in ("native", "marginal")]
        lower = all(e["ci95"][0] > 0 for e in effects)
        more = all(e["extra_complete"] > 0 for e in effects)
        tests[student] = dict(positive_lower_bounds=lower, more_complete=more, passed=lower and more)
    return dict(views=views, fixed=fixed, tests=tests)


def report(inputs, pins):
    need(len(inputs) == len(pins) == 6 and all(pin(p) for p in pins) and len(set(pins)) == 6,
         "six ordered input receipts required")
    sources()
    need(inventory() == EXPECTED, "unregistered input")
    expected = {v: [[t.q.digest() for t in panel(i, v)] for i in range(12)] for v in VIEWS}
    fits, cells, hits, first = {}, {}, {}, {}
    for key, path, digest in zip(ROSTER, inputs, pins, strict=True):
        fits[key], cells[key] = _student(Path(path), key, digest, expected, hits, first)
    matched(fits)
    need(len(hits) == 240, "missing generated identities")
    return dict(version=VERSION, design=DESIGN, panel=EXPECTED, source=SOURCE, seed=42,
                generated=True, credit_hours=0, primary=["P2", "split"], fits=fits,
                resampling=dict(draws=10000, unit="layout", rng="PCG64", seed=42),
                **reduce_panels(cells, _bootstrap()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--inputs", type=Path, nargs=6, required=True)
    parser.add_argument("--sha256", nargs=6, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.inputs, args.sha256), sort_keys=True, indent=2, allow_nan=False))
