"""Generated F2 multi-group DDP rehearsal. Importing this package starts no workers."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

WIDTHS = (256, 288)
TREATMENTS = ("original", "nested", "bypass")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def visits(width, trace, treatment):
    """Validate observed checkpoint requests separately from actual body entries."""
    require(width in WIDTHS and treatment in TREATMENTS, "unknown rehearsal")
    cuts = list(range(0, width, 64))
    groups = cuts[::2]
    if treatment == "original":
        forward, reverse = trace
        require(forward == cuts, "original segment order")
        counts = {}
    else:
        require(
            trace.forward == trace.registered == cuts and trace.groups == groups
            and sorted(trace.backward) == cuts and not trace._inside,
            "incomplete forward or ordinary segment replay",
        )
        if treatment == "nested":
            # Non-reentrant early stop may interrupt the final registration in a group.
            needed = {i for i in cuts if i + 64 < width and (i + 64) % 128}
            require(
                sorted(trace.group_replay) == groups
                and set(groups) <= set(trace.rebuilt) <= set(cuts)
                and needed <= set(trace.nested) <= set(trace.rebuilt)
                and len(set(trace.rebuilt)) == len(trace.rebuilt)
                and len(set(trace.nested)) == len(trace.nested),
                "broken nested replay",
            )
        else:
            require(not (trace.group_replay or trace.rebuilt or trace.nested),
                    "unexpected outer replay")
        reverse = trace.nested + trace.backward
        counts = dict(
            groups=len(trace.groups), replayed_groups=len(trace.group_replay),
            rebuilt_segment_requests=len(trace.rebuilt), nested_entries=len(trace.nested),
            ordinary_entries=len(trace.backward),
        )
    counts.update(forward_entries=len(cuts), backward_entries=len(reverse))
    return dict(offsets=sorted(reverse), counts=counts)


def compare(baseline, candidate, treatment):
    """Match individual rows and both ranks before reporting global counts."""
    require(treatment in TREATMENTS, "unknown treatment")
    require(len(candidate) == len(baseline) == len(WIDTHS), "expected two updates")
    total = Counter()
    for ref, current in zip(baseline, candidate, strict=True):
        require(current["values"] == ref["values"], f"{treatment} numerical difference")
        rows = current["rows"]
        require(len(rows) == len(ref["rows"]) == 4, "incomplete global batch")
        for old, new in zip(ref["rows"], rows, strict=True):
            if treatment != "bypass":
                require(old["visits"]["offsets"] == new["visits"]["offsets"]
                        and old["lease"] == new["lease"],
                        "original and nested segment or CE traces disagree")
            else:
                require(new["lease"]["forward"] == old["lease"]["forward"],
                        "changed forward projection calls")
            total.update(new["visits"]["counts"])
            total.update({"ce_" + key: new["lease"][key] for key in ("forward", "replay", "casts")})
    return dict(total)


def source_digest():
    """Pin the diagnostic, model dispatch, optimizer and core numerical checks."""
    root = Path(__file__).resolve().parent.parent
    files = (
        "outer_ddp/__init__.py", "outer_ddp/__main__.py", "outer_ddp/worker.py",
        "architecture/network.py", "cycle_four/model.py", "cycle_four/reader.py",
        "cycle_two/replay.py", "stream_c4/__init__.py", "stream_c4/optimizer.py",
        "stream_cast/candidate.py", "stream_outer/audit.py", "stream_outer/model.py",
        "stream_outer/geometry.py", "stream_update/adapter.py", "stream_update/state.py",
        "training/train.py", "training/objective.py", "training/targets.py",
    )
    return sha256(b"".join(sha256((root / name).read_bytes()).digest() for name in files)).hexdigest()
