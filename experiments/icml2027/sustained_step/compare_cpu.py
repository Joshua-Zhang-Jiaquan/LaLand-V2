"""Match the two independent CPU trajectories and export only aggregate test results."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


def need(ok):
    if not ok:
        raise ValueError("inconsistent CPU trajectory")


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def _take(path, timed):
    raw = json.loads(path.read_bytes())
    need(raw["version"] == "sustained-step-v1" and raw["backend"] == "gloo"
         and raw["synthetic"] is True and raw["approved"] is False
         and raw["credit_hours"] == 0 and raw["allocation"] is None
         and raw["arm"] == "D2" and raw["width"] == 256 and raw["world"] == 2
         and raw["seed"] == raw["teacher_seed"] == 42 and raw["teacher_source"] == "fresh"
         and len(raw.pop("workers")) == 2 and len(raw["updates"]) == 120)
    previous = 0
    for i, item in enumerate(raw["updates"], start=1):
        workers, mark = item.pop("workers"), item.pop("elapsed_ns")
        seconds = item.pop("seconds")
        sample = item.pop("sections")
        need(item["count"] == i and item["step"] == i + 10882
             and [w["rank"] for w in workers] == [0, 1]
             and all(w["memory"] is None and w["capacity"] is None
                     and 0 < w["seconds"] <= seconds for w in workers)
             and seconds == max(w["seconds"] for w in workers)
             and item.pop("throughput") == 1024 / seconds
             and mark - previous + 1 >= seconds * 1e9)
        previous = mark
        if timed and 9 <= i <= 16:
            need(type(sample) is list and len(sample) == 2)
            for row, w in zip(sample, workers, strict=True):
                need(len(row) == 10 and all(type(x) is float and 0 < x < w["seconds"] for x in row)
                     and sum(row) <= w["seconds"] + 1e-6)
        else:
            need(sample is None)
        if i in (1, 2, 120):
            need(item["state"]["count"] == i)
        else:
            need(item["state"] is None)
        need(len(item["data"]) == 64 and isfinite(item["metrics"]["objective"]))
    need(len({row["data"] for row in raw["updates"]}) == 120)
    return raw


def compare(control, timed):
    a, b = _take(control, False), _take(timed, True)
    need(encode(a) == encode(b))
    return dict(backend="gloo", torch=a["torch"], synthetic=True, width=256, arm="D2",
                ranks=2, seed=42, updates=120, events=8 * 2 * 10,
                equal_trajectory_sha256=sha256(encode(a)).hexdigest(),
                checked_state_counts=[1, 2, 120], independent_reference_updates=2,
                training_credit_hours=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--control", required=True, type=Path)
    p.add_argument("--timed", required=True, type=Path)
    print(json.dumps(compare(**vars(p.parse_args())), sort_keys=True, indent=2))
