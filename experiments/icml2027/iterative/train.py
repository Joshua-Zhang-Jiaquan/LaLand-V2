"""Eight-rank development worker reusing the audited optimizer, trainer and recovery logic."""

from pathlib import Path
import sys

from confirmation_training.binding import bind
from data import read
from evaluation.long_context import digest
from training import train, audit
from .campaign import (
    Recipe,
    design,
    endpoint,
    identity,
    improves,
    scored,
    cycle_plan,
    require,
    check_calendar,
)


def preflight(recipe, root, review):
    """Run on private inputs before admission and again on the worker."""
    require(review["source"] == identity("research"), "different training implementation")
    scored(review["result"], review["operation"], review["result_sha256"])
    layouts = review["layouts"]
    choices = review["extensions"]
    require(
        cycle_plan(layouts, choices) == review["cycle_plan"] and len(layouts) == recipe.cycle,
        "unreviewed cycle",
    )
    if recipe.arm == "A5":
        pair = []
        for arm in ("A4", "A2"):
            other = Recipe(**design(arm, cycle=recipe.cycle))
            report = endpoint(root / other.id, other)
            require(review["scores"][other.id] == digest(report), "changed A5 comparison")
            pair.append(report)
        require(improves(*pair), "four reads held pending joint A4 improvement")
    out = root / recipe.id
    if recipe.steps > 120:
        run = audit.metadata(out)
        require(
            run["recipe"] == recipe.fixed() and run["source"] == review["source"],
            "missing matching hardware probe",
        )
        summary = audit.profiles([out], 16384)["profiles"][0]
        require(
            summary["warmup"] == 20
            and summary["measured"] == 100
            and "cost" in summary
            and review["profiles"][recipe.id] == digest(summary),
            "unreviewed hardware profile",
        )
    if recipe.steps == 2048:
        require([recipe.arm, recipe.repair] in choices[-1], "unselected extension")
        report = endpoint(out, Recipe(**design(recipe.arm, 512, recipe.repair, recipe.cycle)))
        require(review["scores"][recipe.id] == digest(report), "changed screen")


def checked_run(recipe, root, out, device, charge, teacher_path=None):
    require(out.name == recipe.id and out.parent.name == "results", "wrong campaign output")
    private = out.parents[1]
    # The operator pins the reviewed manifest outside the working checkout.
    work = Path(sys.argv[sys.argv.index("--config") + 1]).resolve().parent
    require(work.parent == private / "ledger" / recipe.id, "wrong attempt location")
    expected = read(work / "manifest.json")["iterative_review"]
    require(len(expected) == 64 and all(x in "0123456789abcdef" for x in expected), "review pin")
    review = read(private / "locks" / "iterative-v1" / (expected + ".json"))
    require(
        digest(review) == expected and review["recipes"][recipe.id] == digest(recipe.__dict__),
        "unreviewed recipe",
    )
    require(review["attempts"][recipe.id] == work.name, "attempt changed")
    check_calendar(review["minutes"][recipe.id])
    if work.name == "001":
        require(
            not (out / "latest.json").exists() and not (out / "training.jsonl").exists(),
            "unexpected restart",
        )
    else:
        require(
            digest(read(out / "latest.json")) == review["cursors"][recipe.id],
            "restart cursor changed",
        )
    preflight(recipe, out.parent, review)
    run = bind(train.run, identity=identity)
    return run(recipe, root, out, device, charge, teacher_path)


if __name__ == "__main__":
    bind(train.main, Recipe=Recipe, run=checked_run)()
