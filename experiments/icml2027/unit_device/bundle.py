"""Reproduce all public component totals from an authenticated private attempt."""
from hashlib import sha256
from math import isfinite

from decoder_unit.validate import verify as decoder, GPU
from generated_device.bundle import _blob
from generated_device.machine import full_board
from stable_device import bundle as previous, settings
from sustained_protocol.bundle import _check_dir
from unit_summary import aggregate
from vocab_unit.validate import verify as vocabulary
from . import entry
from .entry import canonical, pin, require, spec

RANKS = tuple(f"unit-{i}" for i in range(8))
CONTROL = ("manifest", "review", "spec", "entered", "exit", "report", "summary")


def shortfall(summary):
    require(summary["usable_for_feasibility"] is True and summary["approved"] is False
            and summary["credit_hours"] == 0 and summary["synthetic"] is True,
            "ineligible prerequisite")
    hi = summary["rates"]["synchronized"]["ci95"][1]
    require(type(hi) in (float, int) and isfinite(hi) and 0 < hi < entry.THRESHOLD,
            "no established rate shortfall")


def basis(folder, review, meta):
    entry.check_review(review)
    prior = review["prior"]
    name = entry.strict.RID
    arithmetic = folder.parents[3]/name/"ledger"/name/"001"
    summary, receipt = previous.replay_timing(folder, arithmetic, prior["ticket"], prior["receipt"])
    shortfall(summary)
    before, ticket = _blob(folder/"manifest.json")
    old, key = _blob(folder/"review.json")
    report, report_pin = _blob(folder/"report.json")
    require(ticket == prior["ticket"] and receipt == prior["receipt"]
            and report_pin == prior["report"] and key == before["review"]
            and old["closed"] == review["closed"]
            and (before["commit"], before["release"]) == entry.PREVIOUS
            and before["commit"] != meta["commit"] and before["release"] != meta["release"]
            and meta["release"] == review["release"], "different prerequisite or reader roster")
    return report


def hardware(device, prior):
    require(type(device) is dict and set(device) == {"device", "model", "torch", "capacity", "flags"}
            and pin(device["device"]) and full_board(device["model"], device["capacity"]),
            "missing device identity")
    settings.validate(device["flags"])
    require(canonical(device["flags"]) == canonical(prior["stability"])
            and device["torch"] == prior["torch"] and device["model"] == prior["allocation"]["model"]
            and device["capacity"] == prior["allocation"]["capacity"],
            "changed accelerator or software contract")


def validate_result(row, branch, capacity):
    if branch == "decoder":
        decoder(row, expected_mode=GPU)
        stages = [row["verification_memory"], row["setup"]["capture"],
                  row["setup"]["eager_before_graph"]]
        stages.extend(p[k] for p in row["paired"] for k in ("eager", "graph"))
        require(all(1000*s["peak_reserved_bytes"] <= 947*capacity for s in stages),
                "decoder exceeded allocator cap")
    else:
        require(branch == "vocabulary", "unknown unit")
        vocabulary(row)
        require(row["protocol"]["device"] == "h100" and row["memory"]["capacity"] == capacity,
                "wrong vocabulary device")


def gather(folder, ticket, prior, start, end):
    require(pin(ticket) and type(start) is type(end) is int and 0 < start < end
            and end-start <= spec()["minutes"]*60_000_000_000, "invalid launcher clock")
    seen, records, hashes = set(), [], {}
    for rank, name in enumerate(RANKS):
        row, hashes[name] = _blob(folder/(name+".json"))
        branch = spec()["branches"][rank]
        require(set(row) == {"rank", "manifest", "hardware", "branch", "start_ns", "end_ns", "result"}
                and type(row["rank"]) is int and row["rank"] == rank
                and row["branch"] == branch and row["manifest"] == ticket
                and type(row["start_ns"]) is type(row["end_ns"]) is int
                and start <= row["start_ns"] < row["end_ns"] <= end,
                "rank, branch or clock mismatch")
        device = row["hardware"]
        hardware(device, prior)
        require(device["device"] not in seen, "repeated physical device")
        seen.add(device["device"])
        validate_result(row["result"], branch, device["capacity"])
        records.append(row["result"])
    return dict(manifest=ticket, workers=hashes), aggregate(records[::2], records[1::2])


def replay(folder, timing, ticket, expected=None):
    """Both input directories must be authenticated. No model imports or GPU access."""
    require(pin(ticket) and (expected is None or pin(expected)), "invalid digest")
    names = {key+".json" for key in CONTROL + RANKS} | {"worker.log"}
    _check_dir(folder, names)
    row, hashes = {}, {}
    for name in CONTROL:
        row[name], hashes[name] = _blob(folder/(name+".json"))
    meta, review = row["manifest"], row["review"]
    entry.check_review(review)
    require(hashes["manifest"] == ticket and set(meta) == {
        "commit", "release", "name", "spec", "review", "phase", "created", "before", "inputs"}
        and pin(meta["commit"]) and meta["name"] == entry.RID+"/001"
        and meta["phase"] == "diagnose" and meta["inputs"] == {}
        and type(meta["before"]) is int and meta["before"] == 0
        and type(meta["created"]) is int and meta["created"] > 0
        and meta["release"] == review["release"]
        and hashes["spec"] == meta["spec"] == review["trial"]
        and hashes["review"] == meta["review"] and canonical(row["spec"]) == canonical(spec()),
        "changed component binding")
    start = row["entered"].get("started_ns")
    end = row["exit"].get("ended_ns")
    require(canonical(row["entered"]) == canonical(dict(manifest=ticket, started_ns=start))
            and canonical(row["exit"]) == canonical(
                dict(manifest=ticket, status=0, entered_ns=start, ended_ns=end)), "incomplete worker")
    prior = basis(timing, review, meta)
    report, public = gather(folder, ticket, prior, start, end)
    require(canonical(row["report"]) == canonical(report)
            and canonical(row["summary"]) == canonical(public), "changed rank report or summary")
    hashes.update(report["workers"])
    receipt = sha256(canonical(hashes)).hexdigest()
    require(expected in (None, receipt), "changed measurement bundle")
    _check_dir(folder, names)
    return public, receipt
