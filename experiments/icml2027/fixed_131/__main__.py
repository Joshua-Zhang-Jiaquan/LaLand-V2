"""Rebuild the fixed-window comparison from original development records only."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

import boundary_snapshot as boundary
from boundary_snapshot.report import report as history
from cycle_four_audit import gates
from donor_65 import run as donor
from donor_65.members import sha
from remote_endpoint.eligibility import reconcile
from shared_stages.capture import identity
from window_gain import __main__ as window, cases, digest
from within_width.analysis import _load, _validate_scores

from . import (
    ARMS,
    DESIGN,
    DOMAINS,
    DRAWS,
    HERE,
    STATES,
    STEPS,
    WIDTH,
    grid,
    report,
    require,
)


def checks(review, arm, stop):
    """Require the complete set of successful decisions, including both extra probes."""
    require(
        review["through"] == stop
        and review["arm"] == arm
        and review["passed"] is (None if stop == 128 else True)
        and gates.is_hash(review["chain"]),
        "missing decision",
    )
    widths = {8834: 16384, **STEPS}
    expected = [
        dict(
            step=k,
            width=w,
            primary=True,
            passed=True,
            probe_131072=True if k in (10882, 11650) else None,
        )
        for k, w in widths.items()
        if k <= stop
    ]
    require(
        digest(review["gates"]) == digest(expected), "incomplete training decisions"
    )
    return review["chain"]


def verify_inputs(pilot, cohorts):
    """Rebuild only the constructed development crops and target byte counts."""
    _, _, groups, _ = donor.members.inventory(pilot)
    require(
        donor.members.summary(pilot)
        == json.loads((donor.DIR / "coverage.json").read_bytes())
        and len(groups) == 2
        and all(len(g) == 20 for g in groups),
        "changed development membership",
    )
    source = donor.Bundle(pilot / "long-dev")
    lengths = donor.dev.byte_lengths(pilot.parent / "hl-next16/raw/tokenizer.json")
    for i, idx in enumerate(groups[0] + groups[1]):
        x = source.x[idx]
        require(
            x.shape == (524288,)
            and x.dtype.kind in "iu"
            and 0 <= int(x.min()) <= int(x.max()) < 248070,
            "bad constructed input",
        )
        for cohort in cohorts:
            for packet in cohort.values():
                reconcile(packet["constructed"][i], x, packet["span"], lengths)


def validate_pair(primary, extra, width):
    # The additional report lacks the primary report's hours and promotion fields.
    # Reconstruct its own metrics without inventing a second charge or decision.
    require(
        width in (65536, 262144)
        and primary["span"] == width
        and extra["span"] == WIDTH
        and set(extra) == set(primary) - {"promotion", "hours"}
        and primary["rows"] == extra["rows"]
        and all(
            primary[k] == extra[k]
            for k in (
                "world",
                "protocol",
                "split",
                "panel",
                "tokenizer",
                "decoder",
                "region_metric",
                "retrieve",
                "metrics",
                "causal",
                "first",
                "denoise",
            )
        ),
        "crossed supplementary report",
    )
    seen = {}
    gates._original(primary, width, seen)
    gates._original(extra, WIDTH, seen)


def replay(root, pilot, stop, witnesses):
    stops = grid(stop)
    require(sha(HERE / "DESIGN.md") == DESIGN, "changed design")
    require(
        len(witnesses) == len(stops) * 8
        and len(set(witnesses)) == len(witnesses)
        and all(gates.is_hash(p) for p in witnesses),
        "missing independent pins",
    )
    pairs = iter(witnesses)
    pins = {(k, a): (next(pairs), next(pairs)) for k in stops for a in ARMS}
    public = history()
    ticket = window.read(
        gates._file(root / "locks" / window.campaign.VERSION, window.TICKET + ".json")
    )
    require(
        window.commitment(ticket) == window.TICKET
        and ticket["panel"] == window.layout.PANEL
        and ticket["version"] == window.campaign.VERSION,
        "wrong registration",
    )
    panels = {k: {} for k in stops}
    extras = {k: {} for k in stops if STEPS[k] != WIDTH}
    evidence = {str(k): {} for k in stops}
    for arm in ARMS:
        folder = root / "results" / f"iterative-v4-{arm.lower()}-s42"
        require(
            folder.resolve(strict=True) == folder.absolute(),
            "redirected development folder",
        )
        chain = None
        for k in (128, 8834, *stops):
            decision = gates.audit(
                folder, k, ticket=ticket, expected=window.TICKET, parent=chain
            )
            chain = checks(decision, arm, k)
            if k not in stops:
                continue
            pin, expected_chain = pins[k, arm]
            require(chain == expected_chain, "unwitnessed gate")
            d, _ = _load(boundary.HERE / "evidence" / f"{arm}-{k}.json", pin)
            require(digest(public[arm, k]) == digest(d), "changed boundary chain")
            identity(arm, k, d)
            width = STEPS[k]
            side = d["sidecars"]
            files = {
                "current": f"step-{k:06d}.json",
                "development": f"dev-{k}.json",
                "profile": f"profile-{width}.json",
                "replay": f"replay-{width}.json",
            }
            if k in extras:
                files["extra"] = f"gate-131072-{k}.json"
            for name, filename in files.items():
                require(
                    sha(gates._file(folder, filename)) == side[name], "changed sidecar"
                )
            primary, _ = _load(folder / files["development"], side["development"])
            _validate_scores(primary, d)
            if k in extras:
                packet, _ = _load(folder / files["extra"], side["extra"])
                validate_pair(primary, packet, width)
                extras[k][arm] = primary
            else:
                packet = primary
            panels[k][arm] = packet
            evidence[str(k)][arm] = dict(
                boundary=pin,
                decision=chain,
                checkpoint=d["checkpoint"],
                positions=d["positions"],
                primary=side["development"],
                panel=side["extra"] if k in extras else side["development"],
            )
    require(
        len({r["checkpoint"] for item in evidence.values() for r in item.values()})
        == len(stops) * 4,
        "duplicate model",
    )
    verify_inputs(pilot, [*panels.values(), *extras.values()])
    links = {
        k: cases(panels[stop]["F2"][k], k, WIDTH)
        for k in ("rows", "constructed", "trials")
    }
    return dict(
        version="fixed-131-v1",
        design=DESIGN,
        ticket=window.TICKET,
        split="development",
        code={name: sha(HERE / name) for name in ("__init__.py", "__main__.py")},
        step=stop,
        width=WIDTH,
        primary=stop == 11650,
        exploratory=True,
        seed=42,
        readers=evidence,
        cases=links,
        transitions=list(STATES),
        panels=dict(constructed=40, trials=40, targets=256, domains=list(DOMAINS)),
        bootstrap=dict(
            draws=DRAWS, generator="PCG64", seed=42, numpy=str(np.__version__)
        ),
        results=report(panels, extras, stop),
    )


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(11394, 11650), required=True)
    parser.add_argument("--pins", nargs="+", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            replay(args.root, args.pilot, args.step, args.pins),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
