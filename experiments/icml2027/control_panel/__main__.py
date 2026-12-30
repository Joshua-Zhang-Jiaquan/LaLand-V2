"""Create one exploratory AR panel from completed private development runs."""

import argparse
from pathlib import Path

from analysis_dev.screens import compare, verify_screen
from campaign.matrix import catalog
from ops.controller import save
from .verify import FIELDS, base, check, costs, encode, pairs, verify


def contrast(left, right):
    scores = compare(left, right)
    return {
        key: {k: scores[group][metric][k] for k in ("estimate", "ci95")}
        for key, (group, metric) in FIELDS.items()
    }


def build(private, reports, control):
    packet = base(control, reports)
    entries = {int(label[:2]): (label, arch) for label, arch in catalog(packet["anchor"]).items()}
    panels, identities = {}, []
    for slot, member in packet["runs"].items():
        panel, identity = verify_screen(private, reports, *entries[int(slot)])
        check(
            all(member[k] == identity[k] for k in ("report", "checkpoint", "arm")),
            "different verified run",
        )
        identities.append((identity["data"], identity["screen"]))
        check(identities[-1] == identities[0], "different training inputs")
        panels[slot] = panel
    runs = packet["runs"]
    packet["contrasts"] = {
        f"{a}-{b}": dict(
            contrast(panels[str(a)], panels[str(b)]),
            **costs(runs[str(a)], runs[str(b)]),
        )
        for a, b in pairs(control)
    }
    verify(encode(packet), reports)
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--control", type=int, choices=range(34, 39), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = args.reports or args.private / "screen" / "reports"
    packet = build(args.private, reports, args.control)
    save(args.out, packet, exclusive=True)
    print(verify(args.out.read_bytes(), reports))
