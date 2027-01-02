"""Strictly local aggregation of verified development-only forecasts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np

from context_trial.report import PIN, check
from relay_pair.ingest import REFERENCE, read_row, pinned, verify_base, release
from screen_ingest import load
from . import classify, describe, grouped_screen, READERS, require


def evaluate(screen, folder, step, summary, pin):
    earlier = pinned(summary, pin)
    require(earlier == json.loads(release(screen, folder, step)["summary.json"]),
            "inconsistent training comparison")
    meta = pinned(REFERENCE, PIN)
    ref = check(meta)
    panels, _ = load(screen, step)
    with np.load(screen / "src" / "development.npz", allow_pickle=False) as z:
        words = z["development"]
    verify_base(meta, words)
    rows, groups, seal = [], [], sha256()
    for i, x in enumerate(words):
        source = folder / f"doc-{i:04d}"
        raw = source.with_suffix(".json").read_bytes()
        seal.update(sha256(raw).digest())
        scores = read_row(raw, source.with_suffix(".npz"), x, meta, i, tokens=True)
        rows.append(scores)
        groups.append(classify(x))
    require(seal.hexdigest() == meta["score_receipts"], "changed input population")
    groups = np.stack(groups)
    loss = {k: np.stack([r[k][0] for r in rows]) for k in READERS}
    hit = {k: np.stack([r[k][1] for r in rows]) for k in READERS}
    result = describe(groups, loss, hit)
    for q in result["totals"]:
        if q["right"] == "contextual":
            k = q["left"]
            require(isclose(q["loss"], ref["comparison"][k]["mean"], abs_tol=1e-12)
                    and isclose(q["points"], ref["accuracy_points"][k]["mean"], abs_tol=1e-12),
                    "difference does not reconcile to the frozen comparison")
    frozen = np.column_stack([loss["contextual"].mean(1), hit["contextual"].mean(1)])
    split = grouped_screen(groups, frozen, panels["credit"][step][:, [2, 7]])
    pair, = [q for q in earlier["pairs"]["pairs"]
             if q["arm"] == "credit" and q["reference"] == "contextual"]
    for name, key in (("loss", "loss"), ("points", "accuracy_pp")):
        require(isclose(sum(x[name] for x in split["halves"]) / 2., pair[key]["mean"],
                        abs_tol=1e-12, rel_tol=0.), "different screen average")
    return dict(frozen=PIN, paired=pin, step=step, forecasts=result, screen=split)


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("screen", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("summary", type=Path)
    p.add_argument("pin")
    a = p.parse_args()
    data = evaluate(a.screen, a.predictions, a.step, a.summary, a.pin)
    print(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
