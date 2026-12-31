"""Verify ordinary post-recovery payloads without deserializing private checkpoints."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

from .cause import REPORT
from . import ARMS, STEP, BATCH, TOKENS, check, read, file_hash, validate_update, stream

STRIDE = 128
STOP = 10880


def shape(arm, step):
    check(
        arm in ARMS
        and type(step) is int
        and STEP < step <= STOP
        and (step - STEP) % STRIDE == 0,
        "unexpected recovery checkpoint",
    )


def folder(root, arm):
    return root / "results" / ("iterative-v4-" + arm.lower() + "-s42")


def inspect(root, arm, step, prior=None):
    shape(arm, step)
    base = folder(root, arm)
    payload = base / f"step-{step:06d}.pt"
    side = payload.with_suffix(".json")
    report = base / f"dev-{step}.json"
    meta = read(side)
    dev = read(report)
    pin = meta["sha256"]
    check(
        meta["step"] == step
        and meta["seed"] == 42
        and meta["recipe"]["arm"] == arm
        and meta["recipe"]["cycle"] == 4
        and meta["world"] == 8
        and meta["hours"] == dev["hours"]
        and meta["tokens"] == TOKENS + (step - STEP) * BATCH
        and not meta.get("blocked"),
        "wrong saved state",
    )
    check(
        dev["split"] == "development"
        and dev["span"] == 65536
        and dev["world"] == 8
        and not dev["retrieve"]
        and not dev["constructed"]
        and dev["causal"] == dev["metrics"]["long"]["nll"]
        and math.isfinite(dev["causal"]),
        "unexpected panel",
    )
    check(
        type(pin) is str and len(pin) == 64 and set(pin) <= set("0123456789abcdef"),
        "invalid checkpoint hash",
    )

    def key(p):
        z = p.stat()
        return (z.st_dev, z.st_ino, z.st_size, z.st_mtime_ns)

    if payload.is_file():
        before = key(payload)
        check(
            before[2] > 0 and file_hash(payload) == pin and key(payload) == before,
            "changed binary checkpoint",
        )
        size = before[2]
    else:
        check(
            prior is not None and not payload.is_symlink() and not payload.exists(),
            "payload missing without historical observation",
        )
        size = prior["size"]
        check(type(size) is int and size > 0, "invalid archived size")
        print(
            arm,
            step,
            "payload rotated, checking prior receipt against metadata only",
            file=sys.stderr,
        )
    obj = dict(
        arm=arm,
        step=step,
        size=size,
        sha256=pin,
        sidecar=file_hash(side),
        dev=file_hash(report),
        positions=meta["tokens"],
        nll=dev["causal"],
    )
    check(read(side) == meta and read(report) == dev, "sidecars changed")
    check(prior is None or obj == prior, "previous observation mismatch")
    return obj


def report(root, through, receipts=None):
    from window_gain import progression as p
    import numpy as np

    check(
        len(through) == len(ARMS)
        and all(
            type(n) is int and STEP <= n <= STOP and (n - STEP) % STRIDE == 0
            for n in through
        )
        and max(through) > STEP,
        "invalid stop list",
    )
    base = p.read(p.ROOT / "evidence/windows-8954.json", p.BASE)
    output = {}
    cache = {}
    for arm, end in zip(ARMS, through, strict=True):
        if end == STEP:
            output[arm] = []
            continue
        times = []
        h = hashlib.sha256()
        for i, (line, v) in enumerate(
            itertools.islice(stream(folder(root, arm) / "training.jsonl"), end), 1
        ):
            if i <= STEP:
                h.update(line)
            else:
                validate_update(i, v)
                times.append(v["seconds"])
        check(
            len(times) == end - STEP
            and h.hexdigest()
            == read(Path(__file__).parent / "stopped.json", REPORT)["reader"][arm][
                "prefix"
            ],
            "recovery prefix or length",
        )
        rows = []
        for step in range(STEP + STRIDE, end + 1, STRIDE):
            prior = (
                read(receipts / f"sha-reader-{arm}-{step}.json") if receipts else None
            )
            value = inspect(root, arm, step, prior)
            link, _, docs = p.audit(root, step, arm, base)
            check(link["checkpoint"] == value["sha256"], "broken payload link")
            x = np.array([[d["short"]["nll"], d["long"]["nll"]] for d in docs])
            check(
                x.shape == (256, 2)
                and math.isclose(
                    x[:, 1].mean(), value["nll"], abs_tol=1e-12, rel_tol=0
                ),
                "development aggregate",
            )
            index = step - STEP
            seconds = math.fsum(times[index - STRIDE : index])
            rows.append(
                dict(
                    receipt=value,
                    record=link["evidence"],
                    short=float(x[:, 0].mean()),
                    seconds=seconds,
                    positions_per_second=BATCH * STRIDE / seconds,
                    optimizer_hours=seconds / 450,
                )
            )
            cache[(arm, step)] = (link, x)
        output[arm] = rows
    pairs = {}
    for step in range(STEP + STRIDE, min(through[:2]) + 1, STRIDE):
        (a, x), (b, y) = (cache[(k, step)] for k in ("F1", "F2"))
        check(
            a["corpus"] == b["corpus"] and a["checkpoint"] != b["checkpoint"],
            "different packets or repeated model",
        )
        rng = np.random.default_rng(42)
        w = [p.fractions(64, rng) for _ in p.STRATA]
        gain = x[:, 1] - y[:, 1]
        context = y[:, 0] - y[:, 1]
        effect = np.stack([gain, context, context - (x[:, 0] - x[:, 1])], -1).reshape(
            4, 64, 3
        )
        boot = sum(u @ v for u, v in zip(w, effect, strict=True)) / 4
        pairs[str(step)] = {
            name: p.summary(effect[:, :, j], boot[:, j], p.STRATA)
            for j, name in enumerate(("F2_vs_F1", "F2_context", "F2_vs_F1_context"))
        }
    return dict(
        split="development",
        after=STEP,
        through=dict(zip(ARMS, through, strict=True)),
        profile=p.BASE,
        readers=output,
        pairs=pairs,
        updates_saved=sum(t - STEP for t in through),
        optimizer_hours_saved=math.fsum(
            v["optimizer_hours"] for group in output.values() for v in group
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--through", nargs=4, type=int)
    parser.add_argument("--payload", nargs=2)
    args = parser.parse_args()
    check((args.payload is None) != (args.through is None), "choose a single mode")
    if args.payload:
        check(args.receipts is None, "cannot create a receipt from an existing one")
        obj = inspect(args.root, args.payload[0], int(args.payload[1]))
    else:
        obj = report(args.root, args.through, args.receipts)
    print(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))
