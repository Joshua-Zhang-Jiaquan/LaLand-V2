"""Reproduce the fixed F2 diagnostic before reporting concentration, with no selection."""

from argparse import ArgumentParser
import json
from pathlib import Path

from guard_replay import run as reference
from guard_replay import require
import guard_risk
from guard_risk import summarize
from donor_65.members import sha

FIRST = "cc4c9431e84c0db1f3f169ec2134e7affe1ea0c15f38c3d5594271caa113aa50"


def check(result, source):
    require(result["cluster_counts"] == source["cluster_counts"])
    require(result["pairs"] == source["pairs"] == 36)
    require(result["targets"] == source["targets"] == 18432)
    for width, cells in result["scores"].items():
        for name, risk in (
            ("guarded", "recipient_risk"),
            ("original", "original_risk"),
            ("strict", "strict_risk"),
        ):
            reference.verify_risk(cells[name], source[risk][width])
        for name, contrast in (("guarded", "over_buffer"), ("over_full_budget", "over_full_budget")):
            actual = cells[name]
            known = source["scores"][width][contrast]
            for key in ("positives", "negatives", "ties"):
                require(actual[key] == known[key])
            require(abs(actual["mean"] - known["mean"]) < 1e-12)
            for a, b in zip(actual["omit_pair"], known["omit_pair"], strict=True):
                require(abs(a - b) < 1e-12)
        for name in ("original", "strict", "full_budget", "strict_budget"):
            delta = cells["guarded"]["mean"] - cells[name]["mean"]
            require(abs(delta - source["scores"][width]["over_" + name]["mean"]) < 1e-12)


def run(*, guard, **kwargs):
    n = len(kwargs["archive"])
    require(n in (1, 2) and (n == 2 or guard == FIRST))
    path = reference.HERE / "evidence" / f"step-{reference.STEPS[n - 1]}.json"
    require(path.resolve() == path and sha(path) == guard)
    outputs = []

    def capture(*args, **kws):
        prior, arrays = reference.recover(*args, **kws)
        outputs.append(arrays)
        return prior, arrays

    verified = reference.c.bind(reference.run, recover=capture)(**kwargs)
    require(
        sha(path) == guard
        and reference.digest(verified) == reference.digest(json.loads(path.read_bytes()))
        and len(outputs) == 1
        and [r["step"] for r in verified["results"]] == list(reference.STEPS[:n])
        and verified["eligible_for_selection"] is False
        and verified["split"] == "training diagnostic"
    )
    reports = []
    for rec, arrays in zip(verified["results"], zip(*outputs[0], strict=True), strict=True):
        result = summarize(*arrays)
        check(result, rec["comparisons"])
        reports.append(dict(step=rec["step"], **result))
    paths = [
        __file__,
        guard_risk.__file__,
        reference.guard_stats.__file__,
        reference.HERE.parent / "dual_history_stats/__init__.py",
    ]
    return dict(
        version="history-concentration-v1",
        arm="F2",
        seed=42,
        split="training diagnostic",
        eligible_for_selection=False,
        parent=guard,
        code=reference.digest([sha(Path(p)) for p in paths]),
        results=reports,
    )


if __name__ == "__main__":
    reference.torch.set_num_threads(1)
    p = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "source", "receipt"):
        p.add_argument("--" + name, type=Path if name == "archive" else str, nargs="+", required=True)
    for name in ("cache", "expected", "parent", "guard"):
        p.add_argument("--" + name, required=True)
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False))
