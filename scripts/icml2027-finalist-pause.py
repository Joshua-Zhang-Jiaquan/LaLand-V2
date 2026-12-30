"""Verify the first clean off-grid pause and export a case-free timing record only."""

import argparse
from pathlib import Path
import hashlib
import json
import re

from crossing_review.live import paired, report
from crossing_review.observation import observe

A = "8a2aa73e13e201eff55a1d03cc0b11bd79482114bd5d7c08790d7208aeb698b8"
S = "8d17d9f1594f5af8cbbf645e656ed67b4fb7ce5939262f73bebed8be050815fb"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    assert path.resolve() == path and path.is_file()
    return json.loads(path.read_bytes())


def approved(private, pin):
    assert re.fullmatch("[0-9a-f]{64}", pin)
    doc = read(private / "locks/phase-c" / (pin + ".json"))
    assert digest(doc) == pin
    return doc


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def snapshot(folder):
    for i in range(4):
        try:
            return paired(folder)
        except ValueError as error:
            if i == 3 or str(error) != "log changed, read again":
                raise


def proof(slot, D, approval):
    LOCK = D / "locks/phase-c"
    price = approval["shortlist"]["target_hours"]
    summary = {x["name"]: x for x in approval["preview"]["results"]}
    (name,) = (s for s in approval["shortlist"]["finalists"] if s.startswith("s" + slot + "-"))
    run = D / "results" / name
    status = D / "ledger" / name / "002"
    req = read(LOCK / (name + "-002-pause.json"))
    closed = read(status / "closed.json")
    assert req["purpose"] == "Phase C first crossing"
    assert (
        req["job"] == closed["job_id"] == read(status / "receipt.json")["job_id"]
        and closed["status"] == "job_succeeded"
    )
    assert read(status / "manifest.json")["phase_c"]["operation"] == req["operation"]
    assert (status / "exit").read_text().split()[0] == "0"
    assert (req["approval"], req["shortlist"], req["name"]) == (A, S, name) and approved(
        D, req["operation"]
    )["name"] == name
    train, cost = snapshot(run)
    events = cost.splitlines(keepends=True)
    stamp = next(
        json.loads(e)
        for e in events
        if json.loads(e)["event"] == "exit" and json.loads(e)["step"] > 512
    )
    end = stamp["step"]
    train = b"".join(train.splitlines(keepends=True)[:end])
    i = next(i for i, e in enumerate(events) if json.loads(e) == stamp)
    cost = b"".join(events[: i + 1])
    hist = observe(train, cost, summary[name])
    live = report(train, cost, summary[name], price)["forecast"]
    assert live["status"] == "observed_within_target" and hist["exit_hours"] == stamp["hours"]
    point = next(k for k in hist["published"] if hist["hours"][k - 1] >= price)
    assert point == live["first_publication"]["step"] == end and point % 128 != 0
    assert 512 < req["step"] < point and req["hours"] == hist["hours"][req["step"] - 1] >= price
    h = hist["hours"][point - 1]
    assert price <= h <= price * 1.02 and summary[name]["prep"] == 0
    path = run / f"step-{point:06d}.pt"
    side = read(path.with_suffix(".json"))
    assert side["hours"] == h and side["step"] == point and side["tokens"] == point * 524288
    assert not (run / f"dev-{point}.json").exists()
    assert path.resolve() == path and path.is_file()
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == side["sha256"]
    return name, dict(
        step=point,
        requested_after=req["step"],
        positions=side["tokens"],
        hours=h,
        over_target_fraction=h / price - 1,
        seconds_after_lower=(h - price) * 450,
        seconds_before_upper=(price * 1.02 - h) * 450,
        checkpoint=side["sha256"],
        training_sha256=sha(train),
        costs_sha256=sha(cost),
        has_automatic_score=False,
    )


def main():
    if not __debug__:
        raise RuntimeError("Enable all receipt checks")
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--slots", nargs="+", choices=("27", "28", "30", "37"), required=True)
    a = p.parse_args()
    assert a.private.resolve() == a.private and not a.private.is_relative_to(
        Path(__file__).resolve().parents[1]
    )
    assert len(set(a.slots)) == len(a.slots)
    packet = approved(a.private, A)
    assert digest(packet["shortlist"]) == S == packet["commitment"]
    price = packet["shortlist"]["target_hours"]
    result = dict(
        protocol="phase-c-manual-crossing-v1",
        approval=A,
        shortlist=S,
        target_hours=price,
        upper_hours=1.02 * price,
        seed=42,
        arms=dict(proof(slot, a.private, packet) for slot in a.slots),
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
