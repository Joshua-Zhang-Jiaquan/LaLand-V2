"""Verify the four initial student recipes on private data without writing or dispatching."""

import argparse
import json
from pathlib import Path

from campaign.matrix import TEACHER, TEACHER_DIGEST
from data import check
from evaluation.long_context import digest
from ops import controller as ops

from . import layout, recipe, train, worker


def verify(pilot, archive):
    cases = layout.commitment(pilot)
    suffixes = layout.commitment(pilot, False)
    check(
        cases == layout.CASES and suffixes == layout.SUFFIXES,
        "development inventory mismatch",
    )
    ticket = dict(
        version=recipe.VERSION,
        source=recipe.identity("research"),
        panel=layout.PANEL,
        cases=cases,
        suffixes=suffixes,
        teacher=TEACHER_DIGEST,
        seed=42,
        minimum_hours=500,
        target_positions=10**10,
        attempts={},
        recipes={},
    )
    configs = [recipe.design(a, 120) for a in recipe.ROSTER]
    for cfg in configs:
        ticket["recipes"][cfg["id"]] = digest(cfg)
        ticket["attempts"][cfg["id"]] = "001"
    # Read one teacher payload. All four manifests must name these exact bytes.
    spec = recipe.spec_for(configs[0], 90)
    check(
        ops.check_inputs(archive, pilot, spec) == {TEACHER: TEACHER_DIGEST},
        "invalid teacher",
    )
    for cfg in configs:
        request = recipe.spec_for(cfg, 90)
        check(
            request["teacher"] == TEACHER
            and cfg["teacher_sha256"] == TEACHER_DIGEST
            and worker.module(request) == "state_loop.train",
            "different training inputs",
        )
        train.preflight(recipe.Recipe(**cfg), archive / "results", ticket)
    return dict(
        arms=list(recipe.ROSTER),
        documents=4 * layout.COUNT,
        controls=40,
        exclusions=layout.exclusions(pilot),
        teacher_verified=True,
        panel=layout.PANEL,
        dispatched=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            verify(args.pilot.resolve(strict=True), args.archive.resolve(strict=True)),
            sort_keys=True,
        )
    )
