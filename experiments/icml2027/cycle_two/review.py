"""Prepare a private reviewed wave. No network or scheduler submission."""

from data import read, sha
from evaluation.long_context import digest, is_hash
from iterative import campaign as previous
from iterative.review import bill
from . import layout
from .campaign import VERSION, Recipe, ROSTER, identity, design, endpoint, require
from .train import preflight, profile


def prepare(private, pilot, commit, arms, steps, minutes, extensions=()):
    require(
        is_hash(commit)
        and 1 <= len(arms) <= 4
        and len(set(arms)) == len(arms)
        and set(arms) <= set(ROSTER)
        and type(minutes) is int
        and 15 <= minutes <= 210,
        "wave",
    )
    prior = private / "ledger" / previous.design("A4")["id"] / "002"
    parent = read(prior / "manifest.json")["iterative_review"]
    require(is_hash(parent), "unverified cycle one")
    old = read(private / "locks" / previous.VERSION / (parent + ".json"))
    require(
        digest(old) == parent
        and read(prior / "closed.json")["status"] == "job_succeeded"
        and old["layouts"] == [layout.dev.PANEL]
        and old["extensions"] == [[]],
        "changed prior cycle",
    )
    release = sha(private / "release" / commit / "files.sha256")
    root = private / "results"
    packet = old["result"]
    require(
        sha(root / "score-finalists" / "complete.json") == packet["receipt"]
        and digest(read(root / "score-finalists" / "index.json")) == packet["worker_index_sha256"],
        "unverified finalist packet",
    )
    ticket = dict(
        version=VERSION,
        commit=commit,
        release=release,
        source=identity("research"),
        parent=parent,
        prior_panel=old["layouts"][0],
        panel=layout.PANEL,
        cases=layout.commitment(pilot),
        suffixes=layout.commitment(pilot, False),
        extensions=list(extensions),
        screen_inventory={},
        recipes={},
        attempts={},
        minutes={},
        cursors={},
        profiles={},
        scores={},
        **{k: old[k] for k in ("result", "result_sha256", "operation")},
    )
    if steps == 2048:
        for arm in ROSTER:
            cfg = Recipe(**design(arm))
            ticket["screen_inventory"][arm] = digest(endpoint(root / cfg.id, cfg, ticket["cases"]))
    configs = {}
    for arm in arms:
        config = design(arm, steps)
        recipe = Recipe(**config)
        rid = recipe.id
        prior = sorted((private / "ledger" / rid).glob("*/request.json"))
        require(len(prior) == {120: 0, 512: 1, 2048: 2}[steps], "unexpected attempt count")
        configs[rid] = config
        ticket["recipes"][rid] = digest(config)
        ticket["attempts"][rid] = f"{len(prior)+1:03d}"
        ticket["minutes"][rid] = minutes
        if prior:
            out = root / rid
            earlier = Recipe(**design(arm, 120 if steps == 512 else 512))
            require(
                read(prior[-1].parent / "closed.json")["status"] == "job_succeeded"
                and (out / "status").read_text().strip() == "complete",
                "incomplete worker",
            )
            report = endpoint(out, earlier, ticket["cases"])
            ticket["profiles"][rid] = digest(profile(out))
            ticket["scores"][rid] = digest(report)
            ticket["cursors"][rid] = digest(read(out / "latest.json"))
        preflight(recipe, root, ticket)
    return dict(ticket=ticket, configs=configs, review=digest(ticket))
