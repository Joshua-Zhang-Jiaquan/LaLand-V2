"""Cycle two is development-only. Each allocation requires a witnessed previous boundary."""

import sys
from pathlib import Path
from confirmation_training.binding import bind
from data import read, sha
from evaluation.long_context import digest, is_hash
from iterative.campaign import scored
from training import audit, train
from . import layout, replay
from .campaign import VERSION, Recipe, identity, require, check_calendar, ROSTER


def profile(out):
    p = audit.profiles([out], 16384)["profiles"][0]
    require(
        p["warmup"] == 20 and p["measured"] == 100 and p["cost"]["sample_step"] == 2,
        "hardware profile",
    )
    workers = read(out / "execution-16384.json")["workers"]
    require(sorted(x["rank"] for x in workers) == list(range(8)), "rank coverage")
    for worker in workers:
        m = worker["mass_audit"]
        require(
            m["coordinates"] > 0 and m["flagged"] == m["nonpositive"] == m["nonfinite"] == 0,
            "memory audit",
        )
    return p


def preflight(recipe, root, review):
    rid = recipe.id
    require(
        review["version"] == VERSION
        and review["source"] == identity("research")
        and review["panel"] == layout.PANEL
        and review["panel"] != review["prior_panel"]
        and is_hash(review["cases"])
        and is_hash(review["suffixes"])
        and review["recipes"][rid] == digest(recipe.__dict__),
        "unreviewed cycle",
    )
    scored(review["result"], review["operation"], review["result_sha256"])
    selections = review["extensions"]
    require(
        len(selections) <= 4
        and len(set(selections)) == len(selections)
        and set(selections) <= set(ROSTER),
        "extension limit",
    )
    if recipe.steps == 120:
        require(review["attempts"][rid] == "001", "new arm required")
        return
    out = root / rid
    previous = 120 if recipe.steps == 512 else 512
    cursor = read(out / "latest.json")
    require(
        cursor["step"] == previous
        and digest(cursor) == review["cursors"][rid]
        and read(out / "run.json")["recipe"] == recipe.fixed()
        and read(out / "run.json")["source"] == review["source"]
        and digest(profile(out)) == review["profiles"][rid],
        "missing hardware review",
    )
    prior = read(out / f"dev-{previous}.json")
    require(
        layout.cases(prior) == review["cases"] and digest(prior) == review["scores"][rid],
        "unreviewed development result",
    )
    if previous == 512:
        require(
            recipe.arm in selections
            and len(review["screen_inventory"]) == len(ROSTER)
            and set(review["screen_inventory"]) == set(ROSTER),
            "no extension review",
        )


def runner():
    evaluate = bind(train.evaluate_dev, development_api=layout.development_api)
    score = bind(train.score, development_api=layout.development_api, evaluate_dev=evaluate)
    return replay.bind_run(bind(train.run, identity=identity, score=score))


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
    if recipe.steps == 120:
        require(
            not (out / "training.jsonl").exists() and not (out / "latest.json").exists(),
            "dirty output",
        )
    require(
        layout.commitment(root) == review["cases"]
        and layout.commitment(root, False) == review["suffixes"],
        "changed development inputs",
    )
    return runner()(recipe, root, out, device, charge, teacher_path)


if __name__ == "__main__":
    bind(train.main, Recipe=Recipe, run=checked_run)()
