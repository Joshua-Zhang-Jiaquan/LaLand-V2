"""Construct precisely the F2 entry allowed by the registered source_131 protocol."""

from pathlib import Path
import argparse
import json

from window_gain import __main__ as window
from . import run


def subset(profile):
    """Do not project any other reader, summary or document."""
    step = profile["step"]
    arm = profile["readers"]["F2"]
    window.require(
        type(step) is int
        and step in run.STEPS
        and type(profile["seed"]) is int
        and profile["seed"] == 42
        and profile["split"] == "development"
        and type(profile["cap"]) is int
        and profile["cap"] == run.CAPS[step]
        and profile["ticket"] == window.TICKET
        and set(profile["readers"]) in ({"F2"}, set(window.ARMS))
        and arm["reported_gate"] is True
        and (arm["blocked"] is False or arm["blocked"] is None)
        and window.is_hash(arm["checkpoint"]),
        "incorrect F2 window profile",
    )
    return dict(
        step=step,
        seed=42,
        split="development",
        ticket=window.TICKET,
        cap=run.CAPS[step],
        readers={"F2": arm},
    )


def project(root, step, checkpoint, chain):
    window.require(
        type(step) is int
        and step in run.STEPS
        and window.is_hash(checkpoint)
        and window.is_hash(chain),
        "missing independent commitments",
    )
    ticket = window.read(
        window._file(root / "locks" / window.campaign.VERSION, window.TICKET + ".json")
    )
    window.require(
        window.commitment(ticket) == window.TICKET
        and ticket["panel"] == window.layout.PANEL
        and ticket["version"] == window.campaign.VERSION,
        "changed round",
    )
    known, _ = window.take(root, "F2", step, ticket, checkpoint)
    window.require(known["checkpoint"] == checkpoint, "checkpoint mismatch")
    projection = subset(
        dict(
            step=step,
            seed=42,
            cap=window.config.STEPS[step - 1][1],
            split="development",
            ticket=window.TICKET,
            readers={"F2": known},
        )
    )
    seals = run.admit(root, projection)
    window.require(
        set(seals) == {"F2"}
        and len(seals["F2"]) == run.STEPS.index(step) + 3
        and seals["F2"][-1] == chain,
        "unexpected F2 gate result",
    )
    return projection


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--step", type=int, required=True, choices=run.STEPS)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--chain", required=True)
    print(
        json.dumps(
            project(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
