"""Audit paired H/L controls and estimate document-cluster uncertainty."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

DOMAINS = ("english", "chinese", "math", "qa")
REPS = 10000
SEED = 42


def require(ok, error):
    if not ok:
        raise ValueError(error)


def read(path):
    return json.loads(path.read_text())


def load_parts(root, modes):
    parts = [read(p) for p in sorted(root.glob("part-*.json"))]
    require(parts, "No completed workers")
    meta = {k: parts[0][k] for k in ("step", "model", "reference", "data", "foundation")}
    rows = {}
    windows = set()
    for part in parts:
        require(all(part[k] == v for k, v in meta.items()), "Mixed checkpoint or corpus")
        require(not windows.intersection(part["windows"]), "Repeated validation window")
        windows.update(part["windows"])
        for r in part["rows"]:
            require(r["window"] in part["windows"] and r["domain"] in DOMAINS, "Unexpected sample")
            require(
                r["n"] > 0 and all(math.isfinite(r[m]) and r[m] >= 0 for m in modes),
                "Invalid score",
            )
            key = tuple(r[k] for k in ("domain", "doc", "window", "offset", "mask", "n"))
            require(key not in rows, "Duplicate piece")
            rows[key] = [r[m] for m in modes]
    require(len(windows) == 32, "Incomplete panel")
    return meta, rows


def training_match(hl, low):
    def log(root):
        rows = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
        return [r for r in rows if 954 < r["step"] <= 1250]

    a, b = log(hl), log(low)
    ra, rb = (read(root / "run.json") for root in (hl, low))
    require(
        ra["variant"] == "iterative" and rb["variant"] == "low" and not rb["history"], "Wrong arms"
    )
    for k in (
        "source",
        "foundation",
        "data",
        "seed",
        "layout",
        "branch",
        "origin",
        "horizon",
        "precision",
        "world",
    ):
        require(ra[k] == rb[k], f"Mismatched {k}")
    diffs = {
        key
        for key in ra["config"].keys() | rb["config"].keys()
        if ra["config"].get(key) != rb["config"].get(key)
    }
    require(diffs <= {"activation_gib", "ce_live_gib"}, "Changed recipe")
    require(
        len(a) == len(b) == 296 and a[0]["restored"] == b[0]["restored"] == 954,
        "Wrong start or duration",
    )
    for i, (x, y) in enumerate(zip(a, b, strict=True), 955):
        require(x["step"] == y["step"] == i and x["positions"] == 524288, "Missing step")
        require(
            all(
                x[k] == y[k]
                for k in ("positions", "sources", "active_targets", "lr_L", "total", "padding")
            ),
            f"Schedule mismatch at {i}",
        )
    require(b[-1]["total"] == 655360000, "Token mismatch")
    return {
        arm: dict(
            steps=len(rows),
            positions=sum(r["positions"] for r in rows),
            active_targets=sum(r["active_targets"] for r in rows),
            seconds=sum(r["seconds"] for r in rows),
            gpu_hours=8 * sum(r["wall_seconds"] for r in rows) / 3600,
        )
        for arm, rows in (("hl", a), ("low", b))
    }


def summarize(rows, modes):
    """Resample whole documents within each domain. Recompute token weights per draw."""
    gen = np.random.default_rng(SEED)
    docs = defaultdict(dict)
    for (domain, doc, window, offset, mask, n), loss in sorted(rows.items()):
        docs[domain].setdefault(doc, np.zeros(len(modes) + 1))[:] += [n, *loss]
    result = {}
    points = []
    samples = []

    def stats(point, draws):
        out = dict(zip(modes, point.tolist(), strict=True))
        for i, mode in enumerate(modes[1:], 1):
            vals = draws[:, i] - draws[:, 0]
            out[mode + "_minus_full"] = dict(
                delta=float(point[i] - point[0]), ci95=np.percentile(vals, [2.5, 97.5]).tolist()
            )
        return out

    for domain in DOMAINS:
        data = np.array(list(docs[domain].values()))
        n = len(data)
        require(n >= 2, "Insufficient document clusters")
        total = data.sum(axis=0)
        point = total[1:] / total[0]
        boot = gen.integers(0, n, size=(REPS, n))
        totals = data[boot].sum(axis=1)
        draws = totals[:, 1:] / totals[:, 0:1]
        entry = result[domain] = stats(point, draws)
        entry.update(
            documents=n,
            targets=int(total[0]),
            largest_document_share=float(data[:, 0].max() / total[0]),
        )
        omit = total - data
        for i, mode in enumerate(modes[1:], 1):
            delta = (omit[:, i + 1] - omit[:, 1]) / omit[:, 0]
            entry[mode + "_minus_full"]["leave_one_document_out_range"] = [
                float(delta.min()),
                float(delta.max()),
            ]
        points.append(point)
        samples.append(draws)
    result["macro"] = stats(np.mean(points, axis=0), np.mean(samples, axis=0))
    return result


def compare(hl_scores, low_scores=None, hl_train=None, low_train=None, fp32=False):
    modes = ["full", "zero_gate"]
    m, rows = load_parts(hl_scores, modes)
    report = dict(
        step=m["step"],
        precision="FP32" if fp32 else "BF16",
        windows=32,
        replicates=REPS,
        seed=SEED,
        pieces=len(rows),
    )
    if low_scores is not None:
        require(
            not fp32 and hl_train and low_train, "Require the two logs with the L-only checkpoint"
        )
        ml, other = load_parts(low_scores, ["low"])
        require(
            rows.keys() == other.keys()
            and all(m[k] == ml[k] for k in ("step", "data", "foundation")),
            "Unpaired development data",
        )
        require(m["step"] == 1250, "Unexpected control step")
        for root, meta in ((hl_train, m), (low_train, ml)):
            require(
                read(root / "step-00001250/complete.json")["digest"] == meta["model"],
                "Checkpoint mismatch",
            )
        report["training"] = training_match(hl_train, low_train)
        modes.append("low")
        for key in rows:
            rows[key].extend(other[key])
    result = report["scores"] = summarize(rows, modes)
    if not fp32:
        require(
            abs(result["macro"]["full"] - m["reference"]) < 1e-5, "Full CE differs from trainer"
        )
        if low_scores is not None:
            require(
                abs(result["macro"]["low"] - ml["reference"]) < 1e-5,
                "L-only CE differs from trainer",
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hl_scores", type=Path)
    for name in ("low-scores", "hl-train", "low-train"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--fp32", action="store_true")
    print(json.dumps(compare(**vars(p.parse_args())), indent=2, allow_nan=False))
