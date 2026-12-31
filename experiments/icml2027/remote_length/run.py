"""Analyze an already-completed matched development replay. No model calls."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from math import log
from pathlib import Path
import sys

import numpy as np
import torch

import dual_history
from donor_65.members import read, require, sha
from evaluation.long_context import is_hash
from remote_endpoint import run as archive, geometry, LONG, CUT, SCORED, SAMPLES
from suffix_cache import engine, index, oracle
from window_gain import digest

from . import one, TARGETS

HERE = Path(__file__).resolve().parent
PLAN = "85c8d869ba43139cb6bb98cd7550462cec09a125197b1e16e53076abbfcdcdd3"


def checked_input(root, pilot, private, pins, checkpoint, chain, receipt, expected):
    """Replay complete likelihood records under the same eligibility checks."""
    require(
        torch.get_num_threads() == 1
        and sha(HERE / "DESIGN.md") == PLAN
        and TARGETS == SCORED == 256
        and SAMPLES == 40
        and geometry()["minimum_index_distance"] == 265985
        and len(pins) == 2
        and all(is_hash(x) for x in (*pins, checkpoint, chain, receipt, expected)),
        "unexpected policy or commitment",
    )
    path = archive.HERE / "evidence" / "step-11778.json"
    require(path.resolve() == path and private.resolve() == private, "redirected file")
    previous = read(path, expected)
    require(previous["receipt"] == receipt, "different development archive")
    header, docs, anchors = archive.bind(root, pilot, pins, checkpoint, chain)
    require(
        header["arm"] == "F2"
        and header["split"] == "development"
        and header["population"] == "constructed"
        and header["seed"] == 42
        and header["step"] == 11778
        and header["positions"] == 10**10
        and header["checkpoint"] == checkpoint
        and len(docs) == 40,
        "wrong reader or cohort",
    )
    stored, h = archive.parent.snapshot(private, receipt, True)
    require(
        len(stored) == 21
        and h.hexdigest() == receipt
        and digest(stored[0]) == digest(header),
        "incomplete paired scores",
    )
    decoded = [archive.prior.decode(i, part) for i, part in enumerate(stored[1:])]
    # This calls the independent neural-effect verifier as well as the full comparison.
    check = dict(binding=header, receipt=receipt, **archive.compare(decoded, anchors))
    require(
        digest(check) == digest(previous) and sha(path) == expected,
        "matched replay changed",
    )
    arrays = np.concatenate([v for v, _, _ in decoded])
    require(arrays.shape == (40, 18, 256) and arrays.dtype == np.float32, "wrong order")
    base = arrays[:, [0, 4]].astype(np.float64)
    return header, docs, base


def run(**kwargs):
    import remote_length_stats as stats
    import dual_history_stats
    import remote_effect

    header, docs, base = checked_input(**kwargs)
    collected = []
    counts = {name: Counter() for name in ("all", "first", "later")}
    order = hashlib.sha256()
    for i, raw in enumerate(docs):
        x = np.frombuffer(raw, dtype="<u4")
        other = np.frombuffer(docs[i ^ 1], dtype="<u4")
        require(
            len(x) == len(other) == LONG and i // 20 == (i ^ 1) // 20,
            "wrong paired row",
        )
        results, freq, token = one(x, other, base[i], CUT)
        collected.append(results)
        order.update(token)
        for k in counts:
            counts[k].update(freq[k])
        if (i + 1) % 4 == 0:
            print((i + 1) // 2, "paired histories checked", file=sys.stderr, flush=True)
    require(
        counts["all"]["targets"] == 10240
        and counts["first"]["targets"] == 320
        and counts["first"] + counts["later"] == counts["all"],
        "incomplete activity",
    )
    arrays = [np.stack(group) for group in zip(*collected, strict=True)]
    metrics = stats.summarize(base, *arrays)
    files = [
        Path(__file__),
        HERE / "__init__.py",
        Path(stats.__file__),
        Path(dual_history_stats.__file__),
        Path(remote_effect.__file__),
        Path(remote_effect.verify.__code__.co_filename),
        Path(dual_history.__file__),
        Path(engine.__file__),
        Path(index.__file__),
        Path(oracle.__file__),
    ]
    return dict(
        version="remote-length-v1",
        arm="F2",
        step=11778,
        seed=42,
        split="development",
        population="constructed",
        evidence=kwargs["expected"],
        receipt=kwargs["receipt"],
        archive_implementation=header["implementation"],
        plan=PLAN,
        implementation=digest([sha(p) for p in files]),
        postings=order.hexdigest(),
        geometry=geometry(),
        observations=counts,
        metrics=metrics,
        nats_per_recipient_target_bound=log(2) / 256,
        numpy=np.__version__,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "private"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("checkpoint", "chain", "receipt", "expected"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--pins", nargs=2, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
