"""Run one fixed panel of development-only prefix interventions on eight GPUs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import sys
import time

from confirmation_ops import ledger
from confirmation_ops.mission import confined
from confirmation_ops.worker import tokenizer
from data import check
from ops import controller as ops
from .registry import OBSERVERS, bind, specification

PACKAGE = "experiments/icml2027/context_ops"


def code(private, commit, *, worker, group):
    src, sha = ledger.release(private, commit, prepare=not worker)
    groups = ["context_ops", "context_dev"]
    if group == "suffix":
        groups.extend(["packed_suffix", "suffix_profile"])
        check(
            (src / Path(PACKAGE).parent / "suffix_profile/__main__.py").is_file(),
            "missing suffix observer",
        )
    for name in groups:
        rel = Path(PACKAGE).parent / name

        def hashes(root):
            return {
                str(p.relative_to(root)): ops.digest(p)
                for p in (root / rel).glob("*")
                if p.suffix in (".sh", ".py")
            }

        check(hashes(src) and hashes(src) == hashes(ops.REPO), "wrong context implementation")
    return src, sha


def admit(private, pilot, args):
    ledger.safe(private, pilot)
    template = ops.read(pilot / "request-003.json")
    ref = ops.read(pilot / "receipt-003.json")["Result"]["job_id"]
    ops.validate_template(template, ops.q("GetJob", dict(job_id=ref)))
    spec = specification(args.group)
    base = confined(private, "ledger", spec["id"])
    check(not base.exists(), "review already attempted")
    src, sha = code(private, args.commit, worker=False, group=spec["group"])
    snap = ops.account(private, template, pilot)
    ops.eligible(snap, spec)
    pins, _ = bind(private, pilot, spec)
    snap = ops.account(private, template, pilot)
    ops.eligible(snap, spec)
    result = dict(
        run=spec["id"],
        release=sha,
        before=snap["committed"],
        count=len(pins),
        minutes=spec["minutes"],
    )
    if not args.submit:
        return dict(dry_run=True, **result)
    base.mkdir(exist_ok=False)
    work = base / "001"
    work.mkdir()
    ops.save(work / "spec.json", spec, True)
    manifest = dict(
        name=spec["id"] + "/001",
        spec=ops.digest(work / "spec.json"),
        commit=args.commit,
        release=sha,
        phase="evaluate",
        inputs=pins,
        before=snap["committed"],
        created=int(time.time()),
    )
    ops.save(work / "manifest.json", manifest, True)
    request = ledger.request(template, src, work, private, pilot, spec)
    request["command"] = shlex.join(
        [
            "bash",
            str(src / PACKAGE / "worker.sh"),
            str(work),
            str(private),
            str(pilot),
            ops.digest(work / "manifest.json"),
        ]
    )
    ledger.safe(private, pilot)
    ops.save(work / "request.json", request, True)
    receipt = ops.q("CreateJob", work / "request.json")
    ops.save(work / "receipt.json", receipt, True)
    j = ops.q("GetJob", dict(job_id=receipt["job_id"]))
    ops.verify(j, request)
    return dict(job=j["job_id"], status=j["status"], **result)


def verify(work, private, pilot, expected):
    ledger.safe(private, pilot)
    check(ops.digest(work / "manifest.json") == expected, "changed attempt")
    m = ops.read(work / "manifest.json")
    check(ops.digest(work / "spec.json") == m["spec"], "changed specification")
    s = ops.read(work / "spec.json")
    check(
        s == specification(s["group"])
        and work == private / "ledger" / s["id"] / "001"
        and m["name"] == s["id"] + "/001"
        and m["phase"] == "evaluate"
        and 0 <= m["before"] <= ops.CAP - 8
        and not (work / "exit").exists(),
        "wrong attempt",
    )
    src, sha = code(private, m["commit"], worker=True, group=s["group"])
    check(sha == m["release"] and src == ops.REPO, "wrong frozen runtime")
    pins, cmd = bind(private, pilot, s, on_worker=True)
    check(pins == m["inputs"], "different inputs")
    return cmd


def main():
    os.umask(0o077)
    if sys.argv[1:2] == ["worker"]:
        check(len(sys.argv) == 6, "worker arguments")
        work, private, pilot = [Path(s).resolve(strict=True) for s in sys.argv[2:5]]
        started = int(time.time())
        cmd = verify(work, private, pilot, sys.argv[5])
        tokenizer(work, pilot)
        ledger.safe(private, pilot)
        minutes = ops.read(work / "spec.json")["minutes"]
        stop = started + 60 * minutes - max(300, 6 * minutes)
        check(stop > time.time(), "insufficient time for observer")
        os.environ["STOP_EPOCH"] = str(stop)
        os.execvp(cmd[0], cmd)
        return
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--private", required=True, type=Path)
    p.add_argument("--pilot", required=True, type=Path)
    p.add_argument("--commit", required=True)
    p.add_argument("--group", required=True, choices=OBSERVERS)
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    private, pilot = a.private.resolve(strict=True), a.pilot.resolve(strict=True)
    with confined(private, "dispatch.lock").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(admit(private, pilot, a), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
