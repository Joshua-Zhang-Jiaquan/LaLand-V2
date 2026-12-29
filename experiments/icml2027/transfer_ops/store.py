"""Bind both new seed-45 arms to one reviewed root, with no runtime override.

The original ledger and all review artifacts remain in private. An optional
output store moves only the new production pair. Never create or repair
a directory, marker or permit in a resolver.
"""

from pathlib import Path
import stat

from confirmation_ops.mission import confined
from data import check
from long_training import contract as c
from ops import controller as ops
from . import protocol as p

STORE = "seed45-output-store-v1"
MARKER = "seed45-store-marker-v1"
FILENAME = ".laland-transfer-store.json"


def directory(path):
    path = p.owner(path, folder=True)
    check(stat.S_IMODE(path.stat().st_mode) == 0o700, "private 0700 output directory required")
    return path


def identify(base, expected):
    path = p.owner(confined(base, FILENAME, file=True))
    info = path.stat()
    check(stat.S_IMODE(info.st_mode) == 0o600 and 0 < info.st_size <= 1024, "store identity file")
    value = c.checked_plan(path, expected)
    check(
        isinstance(value, dict)
        and set(value) == {"protocol", "store_id"}
        and value["protocol"] == MARKER
        and c.is_hash(value["store_id"]),
        "wrong store marker",
    )


def pair_root(private, approval, auth, *, pilot=None, src=None):
    """Read the original locks each time. An unavailable chosen store must fail."""
    check(c.is_hash(approval) and c.digest(auth) == approval, "unbound transfer approval")
    if "output_store" not in auth:
        return confined(private, "transfer", "pairs", approval)

    check(
        auth["kind"] == p.PAIR and pilot is not None and src is not None,
        "output storage is for reviewed transfer pairs only",
    )
    pin = auth["output_store"]
    row = p.pinned(private, pin)
    links = {"allocation", "release", "calibration_approval"}
    check(
        isinstance(row, dict)
        and set(row) == links | {"protocol", "base", "marker"}
        and row["protocol"] == STORE
        and all(c.is_hash(row[k]) and row[k] == auth[k] for k in links)
        and c.is_hash(row["marker"])
        and isinstance(row["base"], str)
        and row["base"].startswith("/")
        and not row["base"].startswith("//")
        and not any(ord(ch) < 32 for ch in row["base"]),
        "incomplete or mismatched output store",
    )
    base = Path(row["base"])
    check(str(base) == row["base"] and base != Path("/"), "noncanonical output store")
    for path in (private, pilot, src, ops.REPO):
        check(
            path.is_absolute()
            and path.resolve() == path
            and path.is_dir()
            and not base.is_relative_to(path)
            and not path.is_relative_to(base),
            "output store overlaps protected paths",
        )
    directory(base)
    identify(base, row["marker"])
    root = directory(confined(base, approval))
    check(root.stat().st_dev == base.stat().st_dev, "pair and marker span mounts")
    return root
