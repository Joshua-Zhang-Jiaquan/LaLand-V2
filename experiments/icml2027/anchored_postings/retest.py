"""Recompute every changed crossover prefix under the continuation-first allocation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation.long_context import digest
from relay_transfer import panel, run as parent, score
from . import VERSION, reader, survey

PIN = "e54eb854a59d962a8effaf99b72820896a4accb7eab60c603c6a08e2e02b38a6"


def registration(root, pilot, expected, source, pin):
    path, binding = parent.preflight(root, pilot, "F2", expected)
    records, chain = parent.snapshot(source, pin, False)
    check(
        chain.hexdigest() == pin and records[0] == binding,
        "original neural receipt changed",
    )
    here = Path(__file__).parent
    registered = here / "evidence/coverage.json"
    check(sha(registered) == PIN, "different admission")
    evidence = json.loads(registered.read_text())
    check(
        evidence["decision"]["eligible_neural"] is True
        and evidence["synthetic"]["panel"] == binding["panel"],
        "proposal not eligible",
    )
    code = digest(
        [
            sha(p)
            for p in (
                here / "DESIGN.md",
                here / "__init__.py",
                here / "reader.py",
                here / "survey.py",
                Path(__file__),
                Path(score.__file__),
            )
        ]
    )
    info = dict(
        prior=binding,
        prior_receipt=pin,
        version=VERSION,
        admission=PIN,
        code=code,
        verification_stride=17,
    )
    return info, records[1:], evidence["synthetic"]["decisions"], path


def validate(value, route):
    check(
        value["address"] == route[0] and value["eligible"] == route[1],
        "neural selection and unweighted replay differ",
    )


def paired(previous, current):
    # Both score calls verify every trial and independently derive gate decisions.
    first = score._rows(previous)
    second = score._rows(current)
    weights = score._weights()

    def success(group):
        _, stats = score._signals(group["main"])
        return {k: t["exact"].reshape(32, 2, 2).all(axis=1) for k, t in stats.items()}

    a, b = success(first), success(second)
    return {k: score._change(b[k], a[k], weights) for k in a}


@torch.inference_mode()
def evaluate(root, pilot, expected, source, pin, private, receipt=None, replay=False):
    header, prior, static, path = registration(root, pilot, expected, source, pin)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "wrong private output",
            )
            custody.emit(private / "bind.json", header)
    records, chain = parent.snapshot(private, receipt, not replay)
    check(records[0] == header, "wrong intervention")
    if not replay:
        m, identity = load(path, expected, panel.SPAN)
        check(
            identity == header["prior"]["registration"]["identity"],
            "different checkpoint",
        )
        variant = reader.view(m)
    routes = []
    changed = verified = 0
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, ((prefix, _), original) in enumerate(
            zip(panel.cases(), prior, strict=True), 1
        ):
            a, b = survey.select(prefix)
            routes.append((a, b))
            validate(original, a)
            move = a[0] != b[0]
            if not move:
                check(a[1:3] == b[1:3], "changed cue on identical address")
            confirm = (i - 1) % header["verification_stride"] == 0 and not move
            changed += int(move)
            verified += int(confirm)
            if i < len(records):
                record = records[i]
            elif move or confirm:
                check(not replay, "missing record")
                record = parent.respond(
                    m,
                    variant,
                    torch.from_numpy(np.array(prefix, copy=True)).long()[None, :],
                )
            else:
                record = original
            validate(record, b)
            check(
                move or record == original,
                "different response for an identical ordered pair",
            )
            if i >= len(records):
                dest = private / parent.FILES[i]
                custody.emit(dest, record)
                check(
                    custody.consume(chain, dest) == record, "failed response readback"
                )
                print(
                    i,
                    "cases complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    check(digest(routes) == static, "different crossover decisions")
    closed, receipt_out = parent.snapshot(private, chain.hexdigest(), False)
    check(closed[0] == header, "different header")
    return dict(
        binding=header,
        split="synthetic-development",
        receipt=receipt_out.hexdigest(),
        changed=changed,
        unchanged_audits=verified,
        fresh_positions=(changed + verified) * panel.WIDTH,
        metrics=score.aggregate(closed[1:]),
        paired=paired(prior, closed[1:]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pilot", "source", "private"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("pin", "expected"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
