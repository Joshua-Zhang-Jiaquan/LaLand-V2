"""Validate the expanded readout on independently prefetched synthetic histories."""

import argparse
import json
from pathlib import Path

import torch

from confirmation_training.binding import bind
from data import check, sha
from evaluation import linked
from evaluation.long_context import digest
from one_index import development
from relay_alignment import reader
from relay_transfer import run as parent, score

from . import commitment, decode, natural, stress_summary

PRIOR = "9bf73c31ec1ca69ecf98cd7eb02af75d60bb371f448aabd4003187a95b8a2c80"


@torch.inference_mode()
def respond(m, variant, x):
    """Full unlabelled prefix, no access to earlier answers or trial identity."""
    check(
        x.shape == (1, parent.panel.WIDTH) and not m.training and not variant.training,
        "bad prefix",
    )
    state = m.commit(x)
    live, diag = linked._read(variant, state, 42, "learned")
    pair = diag["pages"]
    normal, _ = linked._read(m, state, 42, "forced", pair)
    development.equivalent(normal, live)
    active, _ = reader.propose(live[2])
    if active.item():
        predictions = decode.generate(m, live)
        predictions.update(commitment.generate(m, live))
    else:
        ordinary = decode.generate(m, live, ("actual",))["actual"]
        predictions = {k: ordinary for k in (*decode.MODES, *commitment.MODES)}
    return dict(address=pair, eligible=bool(active.item()), predictions=predictions)


def code():
    here = Path(__file__).parent
    return digest(
        [
            natural.code(),
            sha(__file__),
            sha(commitment.__file__),
            sha(here / "PROTOCOL.md"),
            sha(here / "COMMITMENT.md"),
        ]
    )


def preflight(root, pilot, arm, expected):
    check(arm == "F2", "wrong transfer reader")
    path, base = parent.preflight(root, pilot, arm, expected)
    return path, dict(**base, mixture=code(), control=PRIOR)


def verify(records, prior):
    check(len(records) == len(prior) == 240, "incomplete stress test")
    delta = 0.0
    for trial, source in zip(records, prior, strict=True):
        check(
            trial["address"] == source["address"]
            and trial["eligible"] is source["eligible"],
            "route changed",
        )
        for k in ("actual", "intermediate"):
            before = source["predictions"][k]
            now = trial["predictions"][k]
            check(now["ids"] == before["ids"], "different paired prediction")
            delta = max(delta, abs(now["confidence"] - before["confidence"]))
    check(delta < 1.0e-5, "different first probability")
    return delta


def evaluate(root, pilot, expected, source, pin, private, receipt=None, replay=False):
    ref = Path(parent.__file__).parent / "evidence/f2-2048.json"
    check(sha(ref) == PRIOR, "different transfer measurement")
    archive = json.loads(ref.read_bytes())
    check(pin == archive["receipt"], "missing independent transfer receipt")

    def complete(records, registration, last):
        # Compare against the original outputs only after the last response
        # receipt and all input identities are fixed.
        old, raw = parent.snapshot(source, pin, False)
        check(
            raw.hexdigest() == pin
            and old[0] == archive["binding"]
            and all(registration[k] == v for k, v in old[0].items()),
            "different inputs",
        )
        check(
            archive["scorer"] == sha(score.__file__)
            and score.aggregate(old[1:]) == archive["metrics"],
            "original scorer mismatch",
        )
        delta = verify(records, old[1:])
        return dict(
            binding=registration,
            prior_receipt=pin,
            receipt=last,
            split="synthetic-development",
            scorer=digest([sha(stress_summary.__file__), sha(score.__file__)]),
            committed_positions=240 * parent.panel.WIDTH,
            max_first_error=delta,
            metrics=stress_summary.summarize(records, extended=True),
        )

    # Keep the original sequential full-prefill algorithm and custody checks.
    run = bind(
        parent.run.__wrapped__, preflight=preflight, respond=respond, complete=complete
    )
    with torch.inference_mode():
        return run(root, pilot, "F2", expected, private, receipt, replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot", "source", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("pin", "expected"):
        parser.add_argument("--" + name, required=True)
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
