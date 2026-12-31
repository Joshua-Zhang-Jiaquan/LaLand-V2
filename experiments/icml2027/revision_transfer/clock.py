"""Compare the first protected trainer-clock checkpoint for each cycle-four reader."""

import argparse
import json
import math
from pathlib import Path

from context_value import describe
from context_value.__main__ import take
from cycle_four import campaign, layout
from cycle_four_audit.gates import _file, TOKENS
from data import check, read, sha
from evaluation.long_context import digest
from remote_cues.__main__ import REGISTRATION

from . import ARMS, extract, summarize

TARGET = 24.0


def first_crossing(rows):
    """Check the observed post-update bracket independently of the protected pin."""
    previous = 0.0
    for i, row in enumerate(rows, 1):
        t = row["hours"]
        check(
            row["step"] == i
            and row["tokens"] == TOKENS[i]
            and type(t) in (float, int)
            and math.isfinite(t)
            and previous < t,
            "invalid trainer history",
        )
        if t >= TARGET:
            check(
                0 < previous < TARGET and bool(row.get("dev")),
                "cannot isolate trainer pin",
            )
            return dict(step=i, positions=TOKENS[i], previous=previous, after=t)
        previous = t
    raise ValueError("missing crossing")


def read_history(stream):
    for line in stream:
        check(line.endswith("\n"), "truncated history")
        yield json.loads(line)


def run(root, pilot):
    ticket = read(_file(root / "locks" / "iterative-v4", REGISTRATION + ".json"))
    check(
        digest(ticket) == REGISTRATION
        and ticket["version"] == campaign.VERSION
        and ticket["cases"] == layout.commitment(pilot, True)
        and ticket["suffixes"] == layout.commitment(pilot, False),
        "different registered panel",
    )
    clocks, meta, raw = {}, {}, {}
    nll = []
    for arm in ARMS:
        recipe = campaign.Recipe(**campaign.design(arm, 120))
        folder = root / "results" / recipe.id
        with _file(folder, "training.jsonl").open() as stream:
            clocks[arm] = first_crossing(read_history(stream))
        step = clocks[arm]["step"]
        state = read(_file(folder, f"step-{step:06d}.json"))
        check(
            state["cost_steps"] == {"24.0": step}
            and set(state["pins"]) == set(campaign.PINS) | {step}
            and len(state["pins"]) == len(set(state["pins"]))
            and state["hours"] == clocks[arm]["after"]
            and 6144 < step < 8834,
            "wrong protected pin or stage",
        )
        info, loss = take(root, step, arm, ticket, ticket["suffixes"])
        check(
            not info["blocked"] and 0 < info["update_hours"] <= state["hours"],
            "invalid cost state",
        )
        nll.append(loss)
        meta[arm] = info
        report = read(_file(folder, f"dev-{step}.json"))
        with _file(folder, "training.jsonl").open() as stream:
            for _ in range(step):
                line = stream.readline()
        check(
            digest([json.loads(line), state, report]) == info["evidence"]
            and report["retrieve"] is True
            and layout.cases(report) == ticket["cases"],
            "different current report",
        )
        raw[arm] = report
    check(len({r["checkpoint"] for r in meta.values()}) == 4, "aliased readers")
    output = summarize(raw, meta)
    roster = digest(extract(raw["F1"])[0])
    earlier = read(Path(__file__).parent / "evidence/through-6144.json")
    check(
        earlier["registration"] == REGISTRATION and earlier["roster"] == roster,
        "changed cases",
    )
    # The revision_transfer wall-time ratio was designed for common steps.
    # Here steps differ. Keep the raw update-hour counts alongside positions.
    del output["costs"]
    code = digest(
        [
            sha(p)
            for p in (
                __file__,
                summarize.__code__.co_filename,
                take.__code__.co_filename,
                describe.__code__.co_filename,
                layout.__file__,
            )
        ]
    )
    return dict(
        split="development",
        seed=42,
        registration=REGISTRATION,
        panel=ticket["cases"],
        analysis=code,
        target_trainer_hours=TARGET,
        trainer_brackets=clocks,
        readers=meta,
        documents=236,
        draws=10000,
        text=describe(nll),
        revisions=output,
        roster=roster,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pilot"):
        parser.add_argument("--" + k, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
