"""External decisions, bounded wall times, deterministic run IDs and private evidence."""

import os
import re
import stat
import time

from confirmation_ops import policy
from confirmation_ops.mission import confined
from data import check
from long_training import contract as c
from transfer_qualify import protocol as producer
from transfer_training import registration as transfer

VERSION = "seed45-operation-v1"
PROFILE = "calibration"
TRAIN = "train"
OBSERVER = "development131"
PAIR = "training"
COMMON = {
    "protocol",
    "kind",
    "commit",
    "release",
    "template",
    "hardware",
    "allocation",
    "calibration_permit",
}
RUN = r"t(?:0[7-9]|[12][0-9]|3[0-8])-[a-z0-9][a-z0-9-]{0,22}-s45"
HOUR = 3600000


def owner(path, *, folder=False):
    info = path.stat()
    kind = (
        stat.S_ISDIR(info.st_mode)
        if folder
        else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    )
    check(
        path.is_absolute()
        and path.resolve() == path
        and kind
        and info.st_uid == os.geteuid()
        and info.st_mode & 0o077 == 0,
        "private owner-only file or directory required",
    )
    return path


def vault(private):
    return owner(confined(private, "locks", "transfer"), folder=True)


def pinned(private, pin):
    """Never derive an authority pin from a record that depends on that pin."""
    check(c.is_hash(pin), "independent record pin required")
    path = owner(confined(vault(private), pin + ".json", file=True))
    check(0 < path.stat().st_size <= producer.MAX_RECORD, "unexpected record size")
    return c.checked_plan(path, pin)


def artifact(private, pin):
    check(c.is_hash(pin), "record name")
    return owner(confined(vault(private), pin + ".json", file=True))


def committed(row, pin):
    check(
        isinstance(row, dict)
        and c.is_hash(pin)
        and c.digest(row) == pin
        and row["protocol"] == VERSION,
        "unreviewed record",
    )


def window(bounds, *, length=None):
    check(
        type(bounds) is list
        and len(bounds) == 2
        and all(type(v) is int for v in bounds)
        and 0 < bounds[0] < bounds[1]
        and (length is None or bounds[1] - bounds[0] <= length),
        "invalid window",
    )
    return bounds


def designation(row, pin, commit, release, template):
    committed(row, pin)
    production = row["kind"] == PAIR
    extra = (
        {"calibration_approval", "inspections", "pins", "approved", "window"}
        if production
        else set()
    )
    if production and "output_store" in row:
        check(c.is_hash(row["output_store"]), "a pinned output store is required")
        extra.add("output_store")
    check(
        set(row) == COMMON | extra
        and row["kind"] in (PROFILE, PAIR)
        and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", commit)
        and all(c.is_hash(row[k]) for k in COMMON - {"protocol", "kind", "commit"})
        and row["commit"] == commit
        and row["release"] == release
        and row["template"] == c.digest(template),
        "wrong transfer designation, template or release",
    )
    if production:
        window(row["window"], length=120 * 3600)
        check(
            c.is_hash(row["calibration_approval"])
            and c.is_hash(row["approved"])
            and set(row["inspections"]) == set(producer.SLOTS)
            and len(set(row["inspections"].values())) == 4
            and all(c.is_hash(v) for v in row["inspections"].values())
            and all(c.is_hash(v) for v in row["pins"].values())
            and transfer.Pins(**row["pins"]).calibration_release == release,
            "incomplete transfer designation",
        )
    return row


def reservation(value, auth, permit, roots):
    committed(value, auth["allocation"])
    keys = {"commit", "release", "template", "hardware"}
    check(
        set(value)
        == keys
        | {
            "protocol",
            "scratch_id",
            "window",
            "path_seconds",
            "minutes",
            "decision_sha256",
            "producer_sha256",
            "runs",
        }
        and all(value[k] == auth[k] for k in keys)
        and c.is_hash(value["scratch_id"])
        and set(value["runs"]) == set(producer.ROLES)
        and len(set(value["runs"].values())) == 2
        and all(re.fullmatch(RUN, n) for n in value["runs"].values())
        and value["decision_sha256"] == permit["decision_sha256"]
        and value["producer_sha256"] == permit["producer_sha256"]
        and permit["release_sha256"] == auth["release"]
        and type(value["minutes"]) is int
        and 20 <= value["minutes"] <= 2880
        and type(value["path_seconds"]) is int
        and producer.MARGIN < value["path_seconds"] <= 60 * value["minutes"]
        and permit["window"]
        == dict(
            not_before=value["window"][0],
            not_after=value["window"][1],
            path_seconds=value["path_seconds"],
            scratch_sha256=c.digest(str(roots)),
            allocation_sha256=auth["allocation"],
        ),
        "allocation does not bind the reviewed workload",
    )
    window(value["window"])
    producer.check_window(permit["window"], roots)
    return value


def operation(row, pin, approval, designation):
    committed(row, pin)
    calibration = row["kind"] == PROFILE
    check(
        set(row) == {"protocol", "approval", "kind", "slot", "run", "permit", "minutes", "prior"}
        and row["approval"] == approval
        and c.is_hash(approval)
        and row["kind"] in (PROFILE, TRAIN, OBSERVER)
        and calibration == (designation["kind"] == PROFILE)
        and re.fullmatch(RUN, row["run"])
        and c.is_hash(row["permit"])
        and (row["prior"] is None or c.is_hash(row["prior"]))
        and type(row["minutes"]) is int
        and 20 <= row["minutes"] <= (120 if row["kind"] == OBSERVER else 2880)
        and (
            (row["slot"] in producer.SLOTS and row["permit"] == designation["calibration_permit"])
            if calibration
            else row["slot"] is None
        ),
        "invalid transfer operation",
    )
    return row


def spec(op):
    return dict(
        id=op["run"],
        kind="transfer-" + op["kind"],
        phase="transfer",
        config=dict(seed=45),
        minutes=op["minutes"],
        operation=c.digest(op),
    )


def fresh(bounds, minutes):
    now = time.time()
    check(
        bounds[0] <= now and now + minutes * 60 <= bounds[1], "operation outside reserved window"
    )


def resume(grant, prior):
    """The preceding inspection must clear exactly the preceding width."""
    policy.transition(grant, prior)
    if prior and prior["status"] not in ("paused", "profile"):
        widths = list(policy.STAGES)
        i = widths.index(grant["width"])
        check(
            i > 0
            and widths[i - 1] == prior["width"]
            and prior["step"] == policy.STAGES[prior["width"]][-1],
            "skipped transfer boundary",
        )
    if grant["width"] == 65536:
        check(grant["plan"]["policy"] == {"mode": "stream"}, "65K requires streamed execution")
