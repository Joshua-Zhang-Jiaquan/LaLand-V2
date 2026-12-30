"""Audit retained Phase C development checkpoints against the fixed shortlist.

Run from the repository root with experiments/icml2027 on PYTHONPATH. The worker reads
private optimizer payloads but emits only aggregates. Do not use it for qualification.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from crossing_review.live import paired
from crossing_review.observation import observe

C = Path(__file__).resolve().parents[1]


def read(p):
    assert p.resolve() == p and p.is_file()
    return json.loads(p.read_bytes())


def sha(p):
    assert p.resolve() == p and p.is_file()
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pin(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def snapshot(folder):
    """Retry a concurrent append without accepting mixed versions or changing a training file."""
    for i in range(4):
        try:
            return paired(folder)
        except ValueError as error:
            if i == 3 or str(error) != "log changed, read again":
                raise


def review(private, last, slots):
    if not __debug__:
        raise RuntimeError("Enable all receipt checks")
    D = private
    assert D.is_absolute() and D.resolve() == D and not D.is_relative_to(C)
    approval = "8a2aa73e13e201eff55a1d03cc0b11bd79482114bd5d7c08790d7208aeb698b8"
    shortlist = "8d17d9f1594f5af8cbbf645e656ed67b4fb7ce5939262f73bebed8be050815fb"
    base = D / "locks/phase-c"
    q = read(base / (approval + ".json"))
    assert pin(q) == approval and q["commitment"] == pin(q["shortlist"]) == shortlist
    names = q["shortlist"]["finalists"]

    assert len(slots) == len(set(slots)) >= 1 and last in q["pins"] and last > 512
    anchors = None
    output = {}
    for slot in slots:
        (n,) = (v for v in names if v.startswith("s" + str(slot) + "-"))
        f = D / "results" / n
        t = next(u for u in q["preview"]["results"] if u["name"] == n)
        train, events = snapshot(f)
        clock = observe(train, events, t)
        assert last in clock["published"] and read(f / "latest.json")["step"] >= last
        model = q["shortlist"]["screens"][n]
        seq = [json.loads(x) for x in train.splitlines()][:last]
        key = C / "results/icml2027/screens" / (n + ".json")
        report = read(key)
        assert (
            report["checkpoint"] == model["checkpoint"]
            and report["source"] == read(f / "step-000512.json")["source"]
        )
        cols = []
        for k in range(512, last + 1, 128):
            assert k in clock["published"]
            side = f / f"step-{k:06d}.json"
            info = read(side)
            p = f / f"dev-{k}.json"
            dev = read(p)
            assert (
                info["seed"] == 42
                and info["tokens"] == seq[k - 1]["tokens"] == k * 524288
                and info["step"] == k
            )
            assert info["hours"] == dev["hours"] == seq[k - 1]["hours"] == clock["hours"][k - 1]
            assert info["source"] == report["source"] and info["release_sha256"] == model["release"]
            assert info["recipe"] == report["recipe"]
            assert k in q["pins"] and type(dev["retrieve"]) is bool
            assert set(dev["domains"]) == {"english", "chinese", "math", "qa"}
            assert (
                dev["world"] == info["world"] == 8
                and dev["split"] == "development"
                and dev["span"] == 16384
                and dev["protocol"] == "causal-prefix-v1"
            )
            assert (
                dev["panel"] == report["intervals"][-1]["development"]["panel"]
                and dev["tokenizer"] == report["intervals"][-1]["development"]["tokenizer"]
            )
            assert sha(side.with_suffix(".pt")) == info["sha256"]
            if k == 512:
                assert (
                    info["sha256"] == report["checkpoint"]
                    and dev["causal"] == report["intervals"][-1]["development"]["causal"]
                )
            docs = dev["rows"]
            ids = [
                (z["domain"], z["id"], z["source"], z["suffix"], z["tokens"], z["span"])
                for z in docs
            ]
            if anchors is None:
                anchors = ids
            assert ids == anchors and len(ids) == 256 and len(set((z[0], z[1]) for z in ids)) == 256
            assert set((z[0], z[1]) for z in ids) == {
                (s, i) for s in ("english", "chinese", "math", "qa") for i in range(64)
            }
            assert all(x[-2:] == (256, 16384) for x in ids)
            full = [u["long"]["nll"] for u in docs]
            short = [u["short"]["nll"] for u in docs]
            assert all(math.isfinite(v) and v >= 0 for v in full + short)
            assert (
                mean(full) == dev["causal"] == dev["metrics"]["long"]["nll"]
                and mean(short) == dev["metrics"]["short"]["nll"]
            )
            for group in ("english", "chinese", "math", "qa"):
                assert (
                    mean(u["long"]["nll"] for u in docs if u["domain"] == group)
                    == dev["domains"][group]["long"]["nll"]
                )
            group = dict(
                step=k,
                positions=k * 524288,
                checkpoint=info["sha256"],
                sidecar=sha(side),
                development=sha(p),
                trainer_h100_hours=info["hours"],
                text_4k=mean(short),
                text_16k=mean(full),
                domains_16k={s: dev["domains"][s]["long"]["nll"] for s in dev["domains"]},
                retrieval=dev["retrieve"],
            )
            if k > 512:
                rows = seq[k - 128 : k]
                assert len(rows) == 128 and all(
                    0 <= row["mean_gpu_busy"] <= 1
                    and 0 < row["mean_board_fraction"] <= 1
                    and row["throughput"] > 0
                    for row in rows
                )
                group["last_128_updates"] = {
                    z: mean(a[z] for a in rows)
                    for z in (
                        "mean_gpu_busy",
                        "mean_board_fraction",
                        "board_gib",
                        "throughput",
                        "objective",
                    )
                }
            cols.append(group)
        output[n] = cols
    return dict(
        protocol="phase-c-development-progress-v1",
        approval=approval,
        shortlist=shortlist,
        seed=42,
        development_only=True,
        terminal_selection=False,
        documents=256,
        suffix_per_document=256,
        first=512,
        last=last,
        arms=output,
    )


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--through", type=int, required=True)
    p.add_argument("--slots", type=int, nargs="+", choices=(27, 28, 30, 37), required=True)
    a = p.parse_args()
    print(
        json.dumps(review(a.private, a.through, a.slots), sort_keys=True, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
