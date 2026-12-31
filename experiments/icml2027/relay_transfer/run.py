"""Generate isolated neural readouts for the blinded 16K crossover diagnostic."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from adaptive_postings.unigram import reader as adaptive
from confirmation_training.binding import bind
from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import linked
from evaluation.long_context import digest
from one_index import development
from relay_alignment import reader
from remote_cues.__main__ import verified

from . import panel

FILES = ["bind.json"] + [f"case-{i:03d}.json" for i in range(240)]
snapshot = bind(development.snapshot, FILES=FILES)
MODES = ("actual", "intermediate", "reversed")
VERSION = "independent-prefill-v1"


def prediction(m, prepared):
    ids, logits, masked = linked._predict(m, prepared, 42)
    check(
        masked is None and len(ids) == 4 and logits.shape == (1, m.cfg.text_vocab),
        "wrong generation",
    )
    value = logits.float().softmax(-1).max().item()
    check(0 <= value <= 1, "undefined first-token confidence")
    return dict(ids=ids.tolist(), confidence=value)


@torch.inference_mode()
def respond(m, variant, x):
    """No task, label, family, ordinal, geometry or answer width reaches this call."""
    check(
        not m.training
        and not variant.training
        and x.ndim == 2
        and x.size(0) == 1
        and x.size(1) % 32 == 0
        and x.dtype == torch.long
        and m.cfg.decoder == "ar",
        "expected a clean prefix",
    )
    # Intentionally prefill each history independently. No cross-world state alias.
    past = m.commit(x)
    live, routing = linked._read(variant, past, 42, "learned")
    pair = routing["pages"]
    check(
        len(set(pair)) == 2 and min(pair) >= 0 and max(pair) < x.numel() // 16 - 1,
        "nonhistorical address",
    )
    fixed, _ = linked._read(m, past, 42, "forced", pair)
    development.equivalent(live, fixed)
    active, cue = reader.propose(live[2])
    original = prediction(m, live)
    if active.item():
        relay = prediction(m, reader.substitute(live, cue))
        negative = prediction(m, reader.substitute(live, reader.reverse(cue)))
    else:
        check(torch.equal(cue, live[2][5].recent), "veto changed cue")
        relay = negative = original
    return dict(
        address=pair,
        eligible=bool(active.item()),
        predictions=dict(actual=original, intermediate=relay, reversed=negative),
    )


def preflight(root, pilot, arm, expected):
    pin = panel.registered()
    check(pin == panel.PIN and arm in ("F2", "F1"), "not a registered crossover")
    path, source, _, _ = verified(root, pilot, 2048, arm, expected)
    here = Path(__file__).parent
    policy = here.parent / "adaptive_postings"
    inputs = [
        Path(__file__),
        here / "panel.py",
        here / "DESIGN.md",
        here / "__init__.py",
        Path(development.__file__),
        Path(linked.__file__),
        Path(reader.__file__),
        here.parent / "relay_alignment/cue.py",
        here.parent / "one_index/reader.py",
        here.parent / "one_index/lookup.py",
        here.parent / "one_index/training.py",
        *sorted(policy.glob("*.py")),
        *sorted((policy / "unigram").glob("*.py")),
    ]
    return path, dict(
        version=VERSION,
        registration=source,
        panel=pin,
        policy=adaptive.VERSION,
        implementation=digest([sha(p) for p in inputs]),
        prompt_length=panel.WIDTH,
        generated=4,
        precision="cpu-bf16",
        seed=42,
    )


def complete(records, registration, receipt):
    # Labels enter the readout comparison only after the response file is closed.
    from . import score

    check(len(records) == 240, "partial neural records")
    result = score.aggregate(records)
    return dict(
        binding=registration,
        receipt=receipt,
        split="synthetic-development",
        scorer=sha(score.__file__),
        committed_positions=240 * panel.WIDTH,
        metrics=result,
    )


@torch.inference_mode()
def run(root, pilot, arm, expected, private, receipt=None, replay=False):
    path, header = preflight(root, pilot, arm, expected)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "incompatible private path",
            )
            custody.emit(private / "bind.json", header)
    cache, chain = snapshot(private, receipt, not replay)
    check(cache[0] == header, "different checkpoint, panel or policy")
    if not replay and len(cache) < len(FILES):
        m, identity = load(path, expected, panel.SPAN)
        check(identity == header["registration"]["identity"], "different checkpoint")
        variant = adaptive.view(m)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for i, (prefix, _) in enumerate(panel.cases(), 1):
                if i < len(cache):
                    continue
                value = respond(
                    m,
                    variant,
                    torch.from_numpy(np.array(prefix, copy=True)).long()[None, :],
                )
                dest = private / FILES[i]
                custody.emit(dest, value)
                check(
                    custody.consume(chain, dest) == value,
                    "different result after writing",
                )
                print(
                    i,
                    "cases complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    # Verify the entire private prefix before exposing any data to the scorer.
    closed, final = snapshot(private, chain.hexdigest(), False)
    check(closed[0] == header, "different header")
    return complete(closed[1:], header, final.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "pilot", "private"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--arm", choices=("F2", "F1"), required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
