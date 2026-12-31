"""Report confidence using the original post-mixture FP32 vocabulary normalization."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from data import check, sha
from evaluation.long_context import digest
from relay_transfer import run as parent

from . import stress, heads, decode, commitment


def dense(raw, read, distribution):
    """Apply the duplicate-safe source corrections of the deployed copy head."""
    support = read.valid[:, 0]
    indices = read.ids[:, 0].masked_fill(~support, 0)
    base = raw.float() + distribution.log_keep[..., None]
    same = (indices.unsqueeze(-1) == indices.unsqueeze(-2)) & support.unsqueeze(-2)
    grouped = torch.logsumexp(
        distribution.pointer.unsqueeze(-2).masked_fill(~same, -1e30), -1
    )
    leader = support & ~same.tril(-1).any(-1)
    observed = base.gather(-1, indices)
    mixed = torch.logaddexp(observed, distribution.log_copy[..., None] + grouped)
    return base.scatter_add(-1, indices, torch.where(leader, mixed - observed, 0.0))


def choose(raw, read, distribution):
    """The choice remains sparse. Only reported confidence uses the control's softmax."""
    token, logp = heads.choose(raw, read, distribution)
    logits = dense(raw, read, distribution)
    maximum, selected = logits.max(-1)
    check(
        torch.equal(token, selected)
        and torch.allclose(maximum, logp, atol=1.0e-6, rtol=0),
        "dense and sparse source differ",
    )
    # The frozen reference reports logits.float().softmax(-1).max().
    # The generation driver exponentiates the log confidence once for storage.
    return token, logits.softmax(-1).amax(-1).log()


def generation(module):
    adapter = SimpleNamespace(**{**vars(heads), "choose": choose})
    return SimpleNamespace(
        generate=torch.inference_mode()(
            bind(module.generate.__wrapped__, heads=adapter)
        ),
        MODES=module.MODES,
    )


respond = torch.inference_mode()(
    bind(
        stress.respond.__wrapped__,
        decode=generation(decode),
        commitment=generation(commitment),
    )
)


def preflight(root, pilot, arm, expected):
    path, base = stress.preflight(root, pilot, arm, expected)
    return path, dict(
        **base,
        confidence=digest(
            [
                sha(__file__),
                sha(stress.__file__),
                sha(Path(__file__).with_name("NORMALIZATION.md")),
            ]
        ),
    )


_score = bind(stress.evaluate, preflight=preflight, respond=respond)


def evaluate(
    root,
    pilot,
    expected,
    source,
    pin,
    private,
    original,
    original_pin,
    receipt=None,
    replay=False,
):
    result = _score(root, pilot, expected, source, pin, private, receipt, replay)
    new, chain = parent.snapshot(private, result["receipt"], False)
    old, legacy = parent.snapshot(original, original_pin, False)
    check(
        new[0] == result["binding"]
        and chain.hexdigest() == result["receipt"]
        and legacy.hexdigest() == original_pin
        and old[0] == {k: v for k, v in new[0].items() if k != "confidence"},
        "altered comparison registration",
    )
    reference, other = parent.snapshot(source, pin, False)
    check(other.hexdigest() == result["prior_receipt"], "changed control receipt")
    exceed = dict(actual=0, intermediate=0)
    delta = 0.0
    trial_count = 0
    for a, b, c in zip(old[1:], new[1:], reference[1:], strict=True):
        check(
            a["address"] == b["address"]
            and a["eligible"] == b["eligible"]
            and a["predictions"].keys() == b["predictions"].keys(),
            "normalized run changed address",
        )
        for name, p in a["predictions"].items():
            check(
                p["ids"] == b["predictions"][name]["ids"],
                "normalized run changed token",
            )
            trial_count += 1
            if name in exceed:
                err = abs(p["confidence"] - c["predictions"][name]["confidence"])
                exceed[name] += int(err >= 1e-5)
                delta = max(delta, err)
    check(trial_count == 240 * 7, "incomplete replay")
    result["unchanged_generations"] = trial_count
    result["original_confidence"] = dict(
        receipt=original_pin, failed=exceed, max_first_error=delta
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "pilot", "source", "private", "original"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("pin", "expected", "original-pin"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
