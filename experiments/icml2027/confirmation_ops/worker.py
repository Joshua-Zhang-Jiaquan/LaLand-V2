"""Rebuild the private permit from frozen bytes. No scheduler API in the worker."""

import os
from pathlib import Path
import subprocess
import sys
import time

from data import check
from ops import controller as ops
from long_training import contract as c

from . import ledger


def verify(work, private, pilot, expected):
    ledger.safe(private, pilot)
    check(ops.digest(work / "manifest.json") == expected, "changed attempt")
    m = ops.read(work / "manifest.json")
    spec = ops.read(work / "spec.json")
    check(
        work == private / "ledger" / spec["id"] / work.name
        and work.resolve() == work
        and work.name.isdecimal()
        and m["name"] == spec["id"] + "/" + work.name
        and m["spec"] == ops.digest(work / "spec.json")
        and m["phase"] == spec["phase"]
        and 0 <= m["before"] <= ops.CAP - 8
        and not (work / "exit").exists(),
        "wrong operation directory",
    )
    src, sha = ledger.release(private, m["commit"])
    check(src == ops.REPO and sha == m["release"], "not the registered runtime")
    match, seq, command = ledger.plan(
        private, pilot, m["commit"], sha, m["approval"], m["operation"], ignore=work
    )
    check(
        match == spec and m["sequence"] == seq and m["command_sha256"] == c.digest(command),
        "preflight changed",
    )
    return command, spec


def tokenizer(work, pilot):
    wheel = pilot.parent / "runtime/wheels" / ops.TOKENIZERS
    check(ops.digest(wheel) == ops.TOKENIZER_WHEEL, "tokenizer package")
    site = work / "packages"
    check(not site.exists(), "preexisting packages")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-index",
            "--no-deps",
            "--no-compile",
            "--target",
            str(site),
            str(wheel),
        ],
        check=True,
    )
    os.environ["PYTHONPATH"] = str(site) + os.pathsep + os.environ["PYTHONPATH"]
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    subprocess.run(
        [sys.executable, "-c", "import tokenizers; assert tokenizers.__version__=='0.22.2'"],
        check=True,
    )


if __name__ == "__main__":
    started = int(time.time())
    work, private, pilot = [Path(s).resolve(strict=True) for s in sys.argv[1:4]]
    cmd, spec = verify(work, private, pilot, sys.argv[4])
    if spec["kind"] != "paired-smoke":
        tokenizer(work, pilot)
    duration = spec["minutes"] * 60
    stop = started + duration - min(1800, max(300, duration // 10))
    check(stop > time.time(), "insufficient time after admission")
    os.environ["STOP_EPOCH"] = str(stop)
    ledger.safe(private, pilot)
    os.execvp(cmd[0], cmd)
