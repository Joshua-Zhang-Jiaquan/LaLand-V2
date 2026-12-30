"""Check the public progress exporter and keep every previously reviewed row."""

import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

BASE = Path(__file__).resolve().parents[3] / "results/icml2027/finalists/all-four-768.json"
PIN = "e84d755dd639677a8d949f0eb960e17763706808cbbe9472554c8d6b4af2b70a"
ARMS = ("s27-flat-s42", "s28-flat-loop-s42", "s30-flat-ar-loop-s42", "s37-sparse-s42")
DOMAINS = {"english", "chinese", "math", "qa"}
MEASURES = {"mean_gpu_busy", "mean_board_fraction", "board_gib", "throughput", "objective"}
DIGESTS = ("checkpoint", "sidecar", "development")
COLUMNS = {*DIGESTS, "domains_16k", "positions", "step", "text_16k", "text_4k",
           "retrieval", "trainer_h100_hours"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encoded(doc):
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def fields(value, keys):
    return type(value) is dict and value.keys() == keys


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def check_item(row, step, hours, seen):
    keys = COLUMNS if step == 512 else COLUMNS | {"last_128_updates"}
    require(fields(row, keys), "Unexpected checkpoint schema")
    require(
        type(row["step"]) is int and row["step"] == step
        and type(row["positions"]) is int and row["positions"] == step * 524288
        and type(row["retrieval"]) is bool
        and number(row["trainer_h100_hours"]) and row["trainer_h100_hours"] > hours,
        "Unexpected interval, exposure or trainer clock",
    )
    for key in DIGESTS:
        digest = row[key]
        require(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) and digest not in seen,
                "Malformed or reused record digest")
        seen.add(digest)
    loss, groups = row["text_16k"], row["domains_16k"]
    require(
        number(loss) and number(row["text_4k"]) and fields(groups, DOMAINS)
        and all(map(number, groups.values()))
        and abs(mean(groups.values()) - loss) <= 2 * math.ulp(loss),
        "Invalid NLL or unbalanced domain mean",
    )
    if step > 512:
        m = row["last_128_updates"]
        require(fields(m, MEASURES) and all(map(number, m.values()))
                and m["mean_gpu_busy"] <= 1 and 0 < m["mean_board_fraction"] <= 1
                and m["throughput"] > 0 and m["board_gib"] > 0, "Invalid interval measurements")


def verify(raw, sha256, prior=None):
    """Check exact raw bytes, the common step grid and append-only progress."""
    require(hashlib.sha256(raw).hexdigest() == sha256, "Wrong snapshot SHA-256")
    doc = json.loads(raw)
    require(type(doc) is dict and encoded(doc) == raw, "Expected canonical progress JSON")
    last = doc.get("last")
    require(type(last) is int and last in range(768, 2049, 128)
            and fields(doc.get("arms"), set(ARMS)), "Unexpected last step or shortlist")
    if prior is None:
        require(sha256 == PIN, "The initial snapshot must match the pinned report")
    else:
        require(last > prior["last"], "Expected a newer snapshot")
    steps = range(512, last + 1, 128)
    seen = set()
    for name in ARMS:
        series = doc["arms"][name]
        require(type(series) is list and len(series) == len(steps), "Unmatched arms")
        hours = 0
        for k, row in zip(steps, series, strict=True):
            check_item(row, k, hours, seen)
            hours = row["trainer_h100_hours"]
    if prior is not None:
        count = len(prior["arms"][ARMS[0]])
        earlier = {name: series[:count] for name, series in doc["arms"].items()}
        prefix = {**doc, "last": prior["last"], "arms": earlier}
        require(encoded(prefix) == encoded(prior), "Changed prior records or study metadata")
    return doc


def load(source=None, sha256=None, earlier=()):
    doc = verify(BASE.read_bytes(), PIN)
    if source is None and sha256 is None and not earlier:
        return doc
    require(source is not None and sha256 is not None, "Supply both --source and --sha256")
    for path, pin in (*earlier, (source, sha256)):
        doc = verify(Path(path).read_bytes(), pin, doc)
    return doc


def records(doc):
    """Stable interval-major order also preserves the exact CSV prefix on extension."""
    for interval in zip(*(doc["arms"][name] for name in ARMS), strict=True):
        for name, row in zip(ARMS, interval, strict=True):
            yield dict(
                model=name[:3].upper(), arm=name, seed=doc["seed"], step=row["step"],
                positions=row["positions"], documents=doc["documents"],
                suffix_per_document=doc["suffix_per_document"],
                nll_16k=row["text_16k"], nll_4k=row["text_4k"],
                gap_16k_minus_4k=row["text_16k"] - row["text_4k"],
                trainer_h100_hours=row["trainer_h100_hours"],
                checkpoint_sha256=row["checkpoint"], development_sha256=row["development"],
                sidecar_sha256=row["sidecar"],
            )
