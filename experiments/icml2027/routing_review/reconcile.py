"""Match each original CPU outcome to the corresponding training-side GPU result."""

import argparse
from pathlib import Path
import json
import math

import torch

from cycle_four import layout
from cycle_four_audit.gates import _file
from data import read, check, sha
from evaluation import linked
from evaluation.long_context import digest
from one_index import development
from remote_cues.__main__ import verified


def compare(dataset, task):
    rows = [pair for key, pair in dataset if key == task]
    check(len(rows) == 128, "wrong task population")
    out = {"questions": len(rows)}
    for k in ("exact", "first") + (("stale",) if task == "update" else ()):
        counts = []
        for cpu, gpu in rows:
            a, b = cpu["lexical"][k], gpu["learned"][k]
            check(
                type(a) is type(b) is int and a in (0, 1) and b in (0, 1),
                "bad correctness indicator",
            )
            counts.append((a, b))
        out[k] = dict(
            cpu=sum(a for a, b in counts),
            gpu=sum(b for a, b in counts),
            disagreements=sum(a != b for a, b in counts),
        )
    lengths = [q["tokens"] for q, _ in rows]
    out["tokens"] = sum(lengths)
    for measure in ("causal_nll", "first_nll"):
        pairs = [(r["lexical"][measure], s["learned"][measure]) for r, s in rows]
        weights = lengths if measure == "causal_nll" else [1] * len(rows)
        check(
            all(math.isfinite(v) and v >= 0 for r in pairs for v in r), "nonfinite NLL"
        )

        def wmean(values):
            return math.fsum(v * w for v, w in zip(values, weights, strict=True)) / sum(
                weights
            )

        diffs = [a - b for a, b in pairs]
        out[measure] = dict(
            cpu=wmean(a for a, b in pairs),
            gpu=wmean(b for a, b in pairs),
            delta=wmean(diffs),
            absolute=wmean(abs(d) for d in diffs),
            max_absolute=max(map(abs, diffs)),
        )
    return out


def reconcile(root, pilot, arm, expected, private, receipt):
    path, binding, _, _ = verified(root, pilot, 2048, arm, expected)
    raw, pin = development.snapshot(private, receipt, False)
    check(
        pin.hexdigest() == receipt
        and raw[0] == development.header(binding["identity"], expected),
        "wrong CPU source",
    )
    report = read(_file(path.parent, "dev-2048.json"))
    meta = read(_file(path.parent, "step-002048.json"))
    with _file(path.parent, "training.jsonl").open() as f:
        for _ in range(2048):
            row = f.readline()
    check(
        digest([json.loads(row), meta, report]) == binding["evidence"],
        "changed GPU evidence",
    )
    inputs = list(linked.documents(pilot, 0, 1))
    check(
        len(inputs) == 32
        and linked._commitment([m for m, _, _ in inputs]) == linked.BINDINGS
        and layout.cases(report) == binding["panel"],
        "unregistered development data",
    )
    rows = []
    for (identity, _, annotations), cpu, gpu in zip(
        inputs, raw[1:], report["linked"]["records"], strict=True
    ):
        development.validate(cpu, identity, annotations)
        check(all(gpu[k] == v for k, v in identity.items()), "different questions")
        for i, (a, b) in enumerate(zip(cpu["scores"], gpu["answers"], strict=True)):
            check(
                b["query"] == i
                and a["tokens"] == b["tokens"]
                and a["lexical"]["all_pages"] == int(b["selected"] == b["pages"]),
                "order or support changed",
            )
            rows.append((identity["task"], (a, b)))
    results = {k: compare(rows, k) for k in linked.TASKS}
    check(sum(z["tokens"] for z in results.values()) == 1999, "incomplete answers")
    return dict(
        split="development",
        binding=binding,
        source_receipt=receipt,
        implementation=sha(__file__),
        tasks=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pilot", "private"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("arm", "expected", "receipt"):
        parser.add_argument("--" + key, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            reconcile(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
