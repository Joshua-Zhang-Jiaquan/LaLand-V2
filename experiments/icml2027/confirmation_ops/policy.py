"""Fail closed before invoking a frozen paired trainer or the 131K development observer."""

import re

from data import check
from long_training.contract import digest, is_hash

PROTOCOL = "phase-d-operation-v2"
TRAIN = "paired"
PREFLIGHT = "development131"
STAGES = {
    16384: (1, 120, 8834),
    65536: (8835, 8954, 10882),
    131072: (10883, 11002, 11394),
    262144: (11395, 11514, 11650),
    524288: (11651, 11770, 11778),
}
PINS = ("registration", "registered", "approved", "release", "hardware", "endorsement")
FIELDS = {"protocol", "run", "kind", "approval", "permit", "prior", "minutes"}


def designation(approval, pin):
    check(
        is_hash(pin)
        and digest(approval) == pin
        and set(approval) == {"protocol", "commit", *PINS}
        and approval["protocol"] == PROTOCOL
        and all(is_hash(approval[k]) for k in PINS)
        and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", approval["commit"]),
        "changed phase D approval",
    )
    return approval


def operation(spec, pin, authorized):
    check(
        is_hash(pin)
        and digest(spec) == pin
        and set(spec) == FIELDS
        and spec["protocol"] == PROTOCOL
        and spec["kind"] in (TRAIN, PREFLIGHT)
        and is_hash(authorized)
        and spec["approval"] == authorized
        and is_hash(spec["permit"])
        and (spec["prior"] is None or is_hash(spec["prior"]))
        and re.fullmatch(
            r"c(?:0[7-9]|[12][0-9]|3[0-8])-[a-z0-9][a-z0-9-]{0,22}-s4[234]", spec["run"]
        )
        and type(spec["minutes"]) is int
        and 20 <= spec["minutes"] <= (120 if spec["kind"] == PREFLIGHT else 2880),
        "invalid operation",
    )
    return spec


def job(spec):
    train = spec["kind"] == TRAIN
    return dict(
        kind=spec["kind"],
        phase="confirmation" if train else "evaluate",
        minutes=spec["minutes"],
        id=spec["run"] if train else "dev131-" + spec["run"],
        config=dict(seed=int(spec["run"][-2:])),
        operation=digest(spec),
    )


def transition(grant, prior):
    width, start, until = grant["width"], grant["start"], grant["until"]
    check(type(width) is type(start) is type(until) is int and width in STAGES, "invalid stage")
    first, profile, last = STAGES[width]
    check(
        first <= start <= until and until == (profile if start <= profile else last),
        "profile or stage may not be skipped",
    )
    if prior is None:
        check(start == 1 and grant["checkpoint_sha256"] is None, "missing prior stop")
    else:
        check(
            prior["run_id"] == grant["run_id"]
            and prior["step"] + 1 == start
            and is_hash(grant["checkpoint_sha256"])
            and grant["checkpoint_sha256"] == prior["checkpoint_sha256"],
            "wrong parent checkpoint",
        )
        state = prior["status"]
        if state == "paused":
            check(prior["width"] == width and prior["until"] == until, "altered paused stage")
        elif state == "profile":
            check(
                prior["width"] == width
                and start == profile + 1
                and is_hash(prior["receipt_sha256"])
                and grant["qualification_sha256"] == prior["receipt_sha256"],
                "wrong qualification",
            )
        else:
            expected = "preflight_passed" if width == 131072 else "passed"
            check(
                start == first
                and prior["width"] in STAGES
                and prior["width"] < width
                and state == expected
                and is_hash(prior["receipt_sha256"])
                and grant["clearance_sha256"] == prior["receipt_sha256"],
                "boundary did not clear",
            )
    check(
        (
            is_hash(grant["qualification_sha256"])
            if until == last
            else grant["qualification_sha256"] is None
        )
        and (
            grant["clearance_sha256"] is None
            if width == 16384
            else is_hash(grant["clearance_sha256"])
        ),
        "unbound stage proof",
    )


def observer(name, prior, plan):
    check(
        prior
        and prior["run_id"] == name
        and prior["status"] == "preflight_required"
        and prior["width"] == 65536
        and prior["step"] == 10882
        and plan["width"] == 131072
        and is_hash(prior["checkpoint_sha256"])
        and plan["checkpoint_sha256"] == prior["checkpoint_sha256"],
        "131K observer requires a passed 65K training endpoint",
    )
