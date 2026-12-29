"""Validate a reproducible source ledger without loading any external task cases."""

import argparse
import hashlib
import json
from pathlib import Path
import re

EXPECTED = (
    "ruler",
    "longbench",
    "longbench_v2",
    "babilong",
    "nolima",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "winogrande",
    "mmlu",
    "mmlu_pro",
    "ceval",
    "cmmlu",
    "gsm8k",
    "math_500",
    "cmath",
    "boolq",
    "openbookqa",
    "humaneval_plus",
)
REGISTRY = Path(__file__).with_name("registry.json")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_source(spec):
    for field in ("dataset", "scorer"):
        repo = spec[field]
        check(
            re.fullmatch(
                r"https://(?:github\.com/|huggingface\.co/datasets/)[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
                repo["repo"],
            ),
            "unknown source",
        )
        check(
            re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}", repo["revision"]), "source revision required"
        )
    f = spec["scorer"]["entrypoint"]
    check(
        re.fullmatch(r"[a-zA-Z0-9_./-]+\.py", f)
        and not Path(f).is_absolute()
        and ".." not in Path(f).parts,
        "scorer path",
    )
    check(re.fullmatch("[a-f0-9]{64}", spec["scorer_sha256"]), "scorer digest missing")
    check(spec["split"] and type(spec["split"]) == str, "split required")
    if spec["mode"] == "choice":
        check(spec["normalization"] in ("mean", "sum") and spec["limit"] == 0, "choice protocol")
    else:
        check(
            spec["mode"] in ("generate", "isolated_code")
            and spec["normalization"] is None
            and type(spec["limit"]) is int
            and 0 < spec["limit"] <= 4096,
            "generation protocol",
        )
    check(
        (spec["mode"] == "isolated_code") == (spec["id"] == "humaneval_plus"),
        "isolated code protocol",
    )
    # This registry has no authority to release a sealed export.
    check(
        all(
            key in spec and spec[key] is None
            for key in ("export_sha256", "template_sha256", "count")
        ),
        "sealed metadata required",
    )


def audit(registry):
    check(registry["version"] == 1 and registry["state"] == "metadata-only", "unapproved registry")
    entries = registry["suites"]
    check([x["id"] for x in entries] == list(EXPECTED), "missing, reordered or duplicate suite")
    for x in entries:
        verify_source(x)
    return dict(
        suites=len(entries),
        scorer_files=len({x["scorer_sha256"] for x in entries}),
        datasets=len({(x["dataset"]["repo"], x["dataset"]["revision"]) for x in entries}),
        exports=0,
    )


def digest_files(registry, path):
    """Check only previously staged scorer source bytes. Do not import or execute them."""
    audit(registry)
    for spec in registry["suites"]:
        s = spec["scorer"]
        file = path / s["revision"] / s["entrypoint"]
        check(file.resolve().is_relative_to(path.resolve()) and file.is_file(), "missing scorer")
        check(
            hashlib.sha256(file.read_bytes()).hexdigest() == spec["scorer_sha256"], "changed scorer"
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--scorers", type=Path)
    args = a.parse_args()
    r = json.loads(REGISTRY.read_text())
    if args.scorers:
        digest_files(r, args.scorers)
    print(json.dumps(audit(r), sort_keys=True))
