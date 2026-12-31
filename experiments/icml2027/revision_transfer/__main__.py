"""Review all completed revision milestones in the original 16K training panel."""

import argparse
import json
from pathlib import Path
import torch

from data import read, sha
from cycle_four import campaign, layout
from context_value.__main__ import review
from cycle_four_audit.gates import _file
from evaluation.long_context import digest
from remote_cues.__main__ import REGISTRATION
from . import check, extract, ARMS, DRAWS, MILESTONES, summarize


def run(root, pilot, through):
    ticket = read(_file(root / "locks" / "iterative-v4", REGISTRATION + ".json"))
    check(
        digest(ticket) == REGISTRATION
        and layout.commitment(pilot, True) == ticket["cases"],
        "different panel identity",
    )
    short = layout.commitment(pilot, False)
    check(
        through in MILESTONES and set(MILESTONES) <= set(campaign.PINS),
        "not a 16K milestone",
    )
    results = []
    origin = None
    for step in MILESTONES[: MILESTONES.index(through) + 1]:
        ctx = review(
            root, step, ticket=ticket, expected=REGISTRATION, short_panel=short
        )
        check(
            ctx["panel"] == ticket["cases"]
            and not any(r["blocked"] for r in ctx["metrics"].values()),
            "missing pinned retrieval",
        )
        reports = {}
        for arm in ARMS:
            folder = root / "results" / campaign.Recipe(**campaign.design(arm, 120)).id
            report = read(_file(folder, f"dev-{step}.json"))
            meta = read(_file(folder, f"step-{step:06d}.json"))
            with _file(folder, "training.jsonl").open() as f:
                for _ in range(step):
                    text = f.readline()
            check(
                text.endswith("\n")
                and digest([json.loads(text), meta, report])
                == ctx["metrics"][arm]["evidence"],
                "evidence changed",
            )
            reports[arm] = report
        comparison = summarize(reports, ctx["metrics"])
        address = digest(extract(reports["F1"])[0])
        if origin is None:
            origin = address
        check(origin == address, "coverage or case order changed over time")
        results.append(
            dict(
                step=step,
                positions=ctx["positions"],
                readers=ctx["metrics"],
                context_gain={k: ctx["effects"]["context_" + k]["mean"] for k in ARMS},
                **comparison,
            )
        )
    here = Path(__file__).parent
    return dict(
        analysis="revision-transfer-v1",
        split="development",
        seed=42,
        draws=DRAWS,
        registration=REGISTRATION,
        panel=ticket["cases"],
        roster=origin,
        source=digest(
            [sha(here / p) for p in ["__init__.py", "__main__.py", "DESIGN.md"]]
            + [sha(review.__code__.co_filename), sha(layout.__file__)]
        ),
        milestones=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--through", required=True, type=int, choices=MILESTONES)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
