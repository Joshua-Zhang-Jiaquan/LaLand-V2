"""Verify the immutable admission and replace this process with one local torchrun."""

import os
import sys
import time
from pathlib import Path
from .controller import REPO, digest, read, require, validate_spec


def launch_arguments(work, private, pilot, expected):
    require(digest(work / "manifest.json") == expected, "attempt changed")
    m = read(work / "manifest.json")
    require(digest(work / "spec.json") == m["spec"], "experiment changed")
    s = read(work / "spec.json")
    rid = validate_spec(s)
    require(m["name"] == rid + "/" + work.name and s["phase"] == m["phase"], "attempt mismatch")
    require(work == private / "ledger" / rid / work.name and work.name.isdigit(), "wrong location")
    require(
        REPO == private / "release" / m["commit"] and digest(REPO / "files.sha256") == m["release"],
        "wrong release",
    )
    require(
        (pilot.parent / "hl-next16/hold").is_file() and not (private / "pause").exists(),
        "dispatch held",
    )
    target = private / "results" / rid
    require(target.resolve() == target, "invalid output")
    if s["kind"] == "diagnose":
        ck = private / "pins" / s["checkpoint"]
        require(
            not target.exists() and ck.resolve() == ck and ck.is_file(),
            "diagnostic input or output",
        )
        module = ["evaluation.diagnose", "--checkpoint", str(ck), "--repeats", "2"]
    else:
        require(read(work / "config.json") == s["config"], "training config changed")
        module = ["training.train", "--config", str(work / "config.json")]
    args = [
        "torchrun",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=8",
        "--max-restarts=0",
        "--module",
        *module,
        "--data",
        str(pilot),
        "--out",
        str(target),
    ]
    return args, s["minutes"]


def main():
    work, private, pilot = (Path(a).resolve() for a in sys.argv[1:4])
    command, minutes = launch_arguments(work, private, pilot, sys.argv[4])
    os.environ["STOP_EPOCH"] = str(
        int(time.time()) + 60 * minutes - min(1800, max(300, minutes * 6))
    )
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
