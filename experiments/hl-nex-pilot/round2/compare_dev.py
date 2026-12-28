"""Summarize paired frozen-model document losses, retaining no private examples."""
import json
import sys
from pathlib import Path

import numpy as np

DOMAINS = ("english", "chinese", "math", "qa")


def compare(root):
    def read(name):
        return json.loads((root / name).read_text())

    summary = read("summary.json")
    values = {}
    for arm in ("low", "hl"):
        for width in ("512", "4096", "16384", "archive_off"):
            if arm == "low" and width == "archive_off":
                continue
            rows = []
            for domain in DOMAINS:
                scores = [read(f"{arm}-{domain}-{r}.json")["ce"][width] for r in range(8)]
                if np.shape(scores) != (8, 8) or not np.isfinite(scores).all():
                    raise ValueError("Missing rank or invalid CE")
                if abs(np.mean(scores) - summary[arm][domain]["ce"][width]) > 1e-10:
                    raise ValueError("Published average mismatch")
                rows.append(np.ravel(scores))
            values[arm, width] = np.stack(rows)
    rng = np.random.default_rng(42)
    picks = rng.integers(0, 64, size=(10000, 4, 64))

    def paired(x):
        sample = x[np.arange(4)[None, :, None], picks].mean(axis=(1, 2))
        return {"delta": float(x.mean()), "ci95": np.quantile(sample, [0.025, 0.975]).tolist()}

    metrics = {"draws": 10000, "seed": 42, "documents_per_domain": 64, "ce": {}}
    for w in ("512", "4096", "16384"):
        lo, hi = values["low", w], values["hl", w]
        metrics["ce"][w] = {
            "low": float(lo.mean()), "hl": float(hi.mean()), "low_minus_hl": paired(lo - hi)
        }
    for arm in ("low", "hl"):
        metrics[arm + "_4k_minus_16k"] = paired(values[arm, "4096"] - values[arm, "16384"])
    metrics["archive_off_minus_hl"] = paired(values["hl", "archive_off"] - values["hl", "16384"])
    return metrics


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2, allow_nan=False))
