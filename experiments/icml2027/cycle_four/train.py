"""Qualification and gated development on the cycle-four 10B schedule."""

import sys
from pathlib import Path

from confirmation_training.binding import bind
from data import read
from evaluation.long_context import digest, is_hash
from iterative.campaign import check_calendar
from training import audit, train

from . import layout, long_eval, replay
from .campaign import VERSION, Recipe, design, identity, require


def profile(out):
    """Validate the latest completed profile, even during a new width's warmup."""
    step = read(out / "latest.json")["step"]
    first = max(start for start in train.STARTS if start + 119 <= step)
    n = train.STEPS[first - 1][1]
    p = audit.profiles([out], n)["profiles"][0]
    require(
        p["warmup"] == 20 and p["measured"] == 100 and p["cost"]["sample_step"] == first + 1,
        "hardware profile",
    )
    workers = read(out / f"execution-{n}.json")["workers"]
    require(sorted(x["rank"] for x in workers) == list(range(8)), "rank coverage")
    for worker in workers:
        m = worker["mass_audit"]
        require(
            m["coordinates"] > 0 and m["flagged"] == m["nonpositive"] == m["nonfinite"] == 0,
            "memory audit",
        )
    return p


def preflight(recipe, root, review):
    """Use the same reviewed recipe and checkpoint before admission and on all ranks."""
    rid = recipe.id
    require(
        review["version"] == VERSION
        and review["source"] == identity("research")
        and review["panel"] == layout.PANEL
        and is_hash(review["cases"])
        and is_hash(review["suffixes"])
        and review["cases"] != review["suffixes"]
        and review["recipes"][rid]
        == digest(recipe.__dict__)
        == digest(design(recipe.arm, recipe.steps, recipe.seed)),
        "unreviewed cycle four recipe",
    )
    out = root / rid
    cursor = replay.boundary(out, recipe)
    attempt = review["attempts"][rid]
    if cursor is None:
        require(attempt == "001", "new profile required")
        return
    require(attempt.isdecimal() and len(attempt) == 3 and int(attempt) > 1, "bad resume attempt")
    run = read(out / "run.json")
    step = cursor["step"]
    record = read(out / f"step-{step:06d}.json")
    require(
        digest(cursor) == review["cursors"][rid]
        and cursor["sha256"] == record["sha256"]
        and record["step"] == step
        and record["tokens"] == replay.TOKENS[step]
        and record["seed"] == run["seed"] == recipe.seed
        and record["world"] == run["world"] == 8
        and record["recipe"] == run["recipe"] == recipe.fixed()
        and record["source"] == run["source"] == review["source"]
        and record["release_sha256"] == run["release_sha256"] == review["release"]
        and not record.get("blocked")
        and digest(profile(out)) == review["profiles"][rid],
        "unreviewed restart or hardware profile",
    )
    milestone = replay.last_milestone(step)
    prior = read(out / f"dev-{milestone}.json")
    require(digest(prior) == review["scores"][rid], "unreviewed development result")
    stage, n, _ = train.STEPS[milestone - 1]
    if stage == 0:
        require(layout.cases(prior) == review["cases"], "changed 16K score inventory")
        layout.summary(prior)
    else:
        long_eval._checked(prior, n)
    if milestone in train.ENDS:
        require(prior["promotion"] is True, "blocked development gate")
    if step >= train.ENDS[0]:
        # Every longer stage needs the same-checkpoint original-panel reference.
        next_stage = train.STEPS[step][0]
        anchor, *_ = long_eval.references(out, next_stage)
        require(digest(anchor) == review["canonical"][rid], "unreviewed development reference")


def runner():
    return replay.bind_run(bind(train.run, identity=identity, score=long_eval.score))


def checked_run(recipe, root, out, device, charge, teacher_path=None):
    private = out.parents[1]
    work = Path(sys.argv[sys.argv.index("--config") + 1]).resolve().parent
    require(
        out == private / "results" / recipe.id and work.parent == private / "ledger" / recipe.id,
        "wrong run",
    )
    manifest = read(work / "manifest.json")
    pin = manifest["iterative_review"]
    require(is_hash(pin), "bad ticket")
    review = read(private / "locks" / VERSION / (pin + ".json"))
    require(
        digest(review) == pin
        and manifest["release"] == review["release"]
        and manifest["commit"] == review["commit"]
        and review["attempts"][recipe.id] == work.name,
        "wrong ticket",
    )
    check_calendar(review["minutes"][recipe.id])
    preflight(recipe, out.parent, review)
    require(
        layout.commitment(root) == review["cases"]
        and layout.commitment(root, False) == review["suffixes"],
        "changed development inputs",
    )
    return runner()(recipe, root, out, device, charge, teacher_path)


if __name__ == "__main__":
    bind(train.main, Recipe=Recipe, run=checked_run)()
