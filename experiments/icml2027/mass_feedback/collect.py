"""Load the private, independently verified 64-document forecast panel."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from context_trial.report import PIN, check
from history_strata import classify
from relay_pair.ingest import REFERENCE, pinned, read_row, verify_base
from .groups import Forecast, Observation, require
from .replay import READERS, cases, summarize
from .state import POLICIES, State

ROOT = Path(__file__).resolve().parent
DESIGN = "a31f7d4af68fedb24c6421798cade366502b80d821db8c6d25bc1822fbc91d77"


def load(frozen, panel, observations, expected):
    check_hash = sha256((ROOT / "groups.py").read_bytes()).hexdigest()
    require(sha256((ROOT / "DESIGN.md").read_bytes()).hexdigest() == DESIGN, "study changed")
    meta = pinned(REFERENCE, PIN)
    reference = check(meta)
    with np.load(panel, allow_pickle=False) as z:
        words = z["development"]
    verify_base(meta, words)
    previous, now = sha256(), sha256()
    groups, scripts, arrays = [], set(), []
    names = {"history"} | {k + "." + x for k in READERS
                            for x in (*Forecast._fields, *Observation._fields)}
    for i, x in enumerate(words):
        name = f"doc-{i:04d}"
        node = (frozen / (name + ".json")).read_bytes()
        previous.update(sha256(node).digest())
        scores = read_row(node, frozen / (name + ".npz"), x, meta, i, tokens=True)
        receipt = (observations / (name + ".json")).read_bytes()
        now.update(sha256(receipt).digest())
        r = json.loads(receipt)
        b = (observations / (name + ".npz")).read_bytes()
        require(r["i"] == i and r["design"] == DESIGN and r["adapter"] == check_hash
                and r["measurement"] == sha256(node).hexdigest()
                and r["output"] == sha256(b).hexdigest(), "unpaired forecast capture")
        scripts.add(r["script"])
        with np.load(BytesIO(b), allow_pickle=False) as z:
            require(set(z.files) == names and len(z.files) == len(names), "wrong forecast fields")
            data = {k: z[k] for k in z.files}
        groups.append(classify(x))
        require(np.array_equal(data["history"], groups[-1]), "different history")
        for k in READERS:
            winner = data[k + ".original"]
            require(np.array_equal(data[k + ".loss"], scores[k][0])
                    and np.array_equal(data[k + ".correct"][np.arange(256), winner], scores[k][1]),
                    "cannot recover frozen scores")
        arrays.append(data)
    require(previous.hexdigest() == meta["score_receipts"] and now.hexdigest() == expected
            and len(scripts) == 1, "broken sealed sequence of forecast receipts")

    def stack(cls, k):
        return cls(*(np.stack([a[k + "." + field] for a in arrays]) for field in cls._fields))

    matrices = {k: (stack(Forecast, k), stack(Observation, k)) for k in READERS}
    for k, (_, a) in matrices.items():
        hits = np.take_along_axis(a.correct, a.original[:, :, None], axis=2)
        require(abs(a.loss.mean() - reference["nll"][k]) < 1.e-12
                and hits.mean() == reference["accuracy"][k], "original population changed")
    return matrices, np.stack(groups), scripts.pop()


def clocks(matrices):
    """Five rotations on long groups. Process CPU clocks can be coarse on this host."""
    from time import get_clock_info
    ns = {k: {p: [] for p in POLICIES} for k in READERS}
    rows = tuple(cases(matrices))
    for k in READERS:
        history = [(f, a) for reader, f, a in rows if reader == k]
        for t in range(len(POLICIES)):
            for p in POLICIES[t:] + POLICIES[:t]:
                start = process_time_ns()
                for f, a in history:
                    s = State(p)
                    for i in range(len(f.mass)):
                        s.predict(f.mass[i], f.peak[i], f.priority[i])
                        s.observe(a.group[i])
                ns[k][p].append(process_time_ns() - start)
    out = []
    for k in READERS:
        for p in POLICIES:
            own, ref = (np.array(ns[k][v])/16384000. for v in (p, "original"))
            require(len(own) == 5 and own.min() > 0., "incomplete clock")
            out.append(dict(reader=k, policy=p, documents=64, targets=16384,
                            mean_us=float(own.mean()), median_us=float(np.median(own)),
                            delta_us=float((own-ref).mean()), sweeps=ns[k][p],
                            nominal_resolution_s=get_clock_info("process_time").resolution,
                            p90_us=float(np.quantile(own, .9))))
    return out


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("frozen", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("receipt")
    p.add_argument("--clocks", action="store_true")
    a = p.parse_args()
    matrices, history, script = load(a.frozen, a.panel, a.observations, a.receipt)
    result = dict(design=DESIGN, frozen=PIN, receipt=a.receipt, source=script)
    if a.clocks:
        result["clocks"] = clocks(matrices)
    else:
        result["comparison"] = summarize(matrices, history)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
