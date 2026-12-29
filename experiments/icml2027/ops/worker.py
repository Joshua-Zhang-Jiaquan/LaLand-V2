"""Verify the immutable admission and replace this process with one local torchrun."""

import os
import sys
import subprocess
import time
from pathlib import Path
from .controller import (
    finalist_plan,
    score_module,
    seed_inputs,
    train_module,
    REPO,
    TOKENIZERS,
    TOKENIZER_WHEEL,
    digest,
    read,
    require,
    validate_spec,
)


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
    for name, h in m.get("inputs", {}).items():
        f = private / name
        require(
            f.resolve() == f and f.is_file() and read(f.with_suffix(".json"))["sha256"] == h,
            "input changed",
        )
    if s["kind"] == "qualify":
        require(not target.exists() and m.get("inputs") == {}, "synthetic input or output")
        cli = REPO / "experiments/icml2027/long_probe/qualify.py"
        require(cli.is_file() and cli.resolve() == cli, "missing qualification CLI")
        return [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=8",
            "--max-restarts=0",
            "--no-python",
            sys.executable,
            "-I",
            "-B",
            "-u",
            str(cli),
            "--source-sha256",
            s["source"],
            "--out",
            str(target),
        ], s["minutes"]
    if s["kind"] == "diagnose":
        ck = private / "pins" / s["checkpoint"]
        require(
            not target.exists() and ck.resolve() == ck and ck.is_file(),
            "diagnostic input or output",
        )
        module = ["evaluation.diagnose", "--checkpoint", str(ck), "--repeats", "2"]
    elif s["kind"] == "score":
        require(not target.exists() and set(s["checkpoints"]) == set(m["inputs"]), "score inputs")
        module = [
            score_module(s),
            "--checkpoint",
            *(str(private / name) for name in s["checkpoints"]),
        ]
        if score_module(s) == "seed_dev":
            extra = seed_inputs(private, m["inputs"])
            require(extra == m.get("seed_inputs"), "changed S24 review files")
            (checkpoint,) = s["checkpoints"]
            report = private / "screen/reports/s24-latent-persistent-s42.json"
            module.extend([
                "--sha256", m["inputs"][checkpoint],
                "--report", str(report), "--report-sha256", extra["report"],
                "--dev-sha256", extra["development"],
            ])
        if score_module(s) == "context_dev":
            module.extend(["--sha256", *(m["inputs"][name] for name in s["checkpoints"])])
            if s["id"] == "score-r8":
                module.append("--extrapolate")
        if "finalist_plan" in s:
            module.insert(1, "run")
            module.extend(
                ["--plan", str(finalist_plan(private, s)), "--expected", s["finalist_plan"]]
            )
        if s.get("position"):
            module.append("--position")
        if s["oracle"]:
            module.append("--oracle")
        if s.get("head_off"):
            module.append("--head-off")
        if s["language"]:
            module.append("--language")
    else:
        require(read(work / "config.json") == s["config"], "training config changed")
        module = [train_module(s), "--config", str(work / "config.json")]
        if s.get("teacher"):
            require(m["inputs"] == {s["teacher"]: s["config"]["teacher_sha256"]}, "unbound teacher")
            module.extend(["--teacher", str(private / s["teacher"])])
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
    spec = read(work / "spec.json")
    if spec["kind"] == "score" or spec.get("config", {}).get("model") in ("research", "controls"):
        wheel = pilot.parent / "runtime/wheels" / TOKENIZERS
        require(digest(wheel) == TOKENIZER_WHEEL, "tokenizer package")
        site = work / "packages"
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
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
