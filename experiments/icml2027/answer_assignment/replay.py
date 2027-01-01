"""Regrade the saved responses. No inference or model selection."""

from argparse import ArgumentParser
import json
from math import fsum
from pathlib import Path
import numpy as np

from distant_sums import custody
from distant_sums.panel import DIGITS, families
from digit_loss import replay as raw
from .parts import measure
from .report import ARMS, DESIGN, LABELS, METRICS, SIGNS, audit, digits, eq, need, sums


def pair(live, other, draws):
    need(len(live) == len(other) == 40 and draws.shape == (10000, 40))
    out = {}
    for key in METRICS:
        d = np.asarray(
            [SIGNS[key] * (a[key] - b[key]) for a, b in zip(live, other, strict=True)],
            dtype=np.float64,
        )
        low, high = np.quantile(d[draws].mean(axis=1), [0.025, 0.975], method="linear")
        out[key] = [fsum(d) / 40, float(low), float(high)]
    return out


def reader(pilot, arm, folder, ref):
    aggregate = sums.HERE / "evidence" / (arm + "-11650.json")
    archived, meta = raw.audit(arm, pilot, folder, aggregate, ref["aggregate"])
    need(ref == meta)
    rows, _ = custody.snapshot(folder, ref["receipt"], False)
    raw_scores = {k: [] for k in LABELS}
    for f, case in zip(families(pilot, 262144), rows[1:], strict=True):
        need(f.pin() == case["pin"])
        col = [DIGITS.index(v[0]) for v in f.labels]
        need(len(set(col)) == 4)
        for mode, values in raw_scores.items():
            t = [[r[mode]["digits"][i] for i in col] for r in case["rows"]]
            v = measure(t)
            eq(
                -fsum(t[i][i] for i in range(4)) / 4,
                archived[mode][len(values)]["first_nll"],
            )
            raw_scores[mode].append(v)

    def avg(seq):
        return {k: fsum(x[k] for x in seq) / len(seq) for k in METRICS}

    need(all(len(g) == 40 for g in raw_scores.values()))
    levels = {
        lang: {mode: avg(g[s]) for mode, g in raw_scores.items()}
        for lang, s in (
            ("english", slice(0, 20)),
            ("chinese", slice(20, 40)),
            ("all", slice(0, 40)),
        )
    }
    return raw_scores, levels


def run(pilot, folders, digest):
    original = sums.read(digits.HERE / "errors.json", digest)
    digits.audit(original)
    out = {
        k: original[k] for k in ("panel", "step", "span", "training_seed", "resampling")
    }
    out.update(protocol=DESIGN, digit_hash=digest, readers={}, contrasts={})
    draws = raw.draws()
    live = {}
    for a in ARMS:
        rows, out["readers"][a] = reader(pilot, a, folders[a], original["readers"][a])
        live[a] = rows["live"]
        out["contrasts"][a] = {
            k: pair(live[a], v, draws) for k, v in rows.items() if k != "live"
        }
    out["contrasts"]["F2_vs_F1"] = pair(live["F2"], live["F1"], draws)
    audit(out)
    return out


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "f1", "f2"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--errors-sha256", required=True)
    args = p.parse_args()
    data = run(args.pilot, {"F1": args.f1, "F2": args.f2}, args.errors_sha256)
    print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))
