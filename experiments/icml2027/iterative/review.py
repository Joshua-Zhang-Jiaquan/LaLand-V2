"""Construct a development review from independently witnessed files. No scheduler calls."""

from dataclasses import asdict
from campaign.matrix import TEACHER
from data import read, sha
from evaluation.long_context import digest, is_hash
from training import audit

from .campaign import Recipe, VERSION, cycle_plan, design, endpoint, identity, require, scored
from .train import preflight


def bill(recipe, root, hours):
    """Charge the pre-existing teacher once per scientific comparison."""
    require(0 < hours < float("inf"), "missing trainer cost")
    if recipe.teacher_sha256 is None:
        return hours
    receipt = read((root / TEACHER).with_suffix(".json"))
    require(
        receipt["sha256"] == recipe.teacher_sha256 and 0 < receipt["hours"] < float("inf"),
        "unpriced teacher",
    )
    return hours + receipt["hours"]


def prepare(private, commit, release, packet, packet_pin, operation, layouts, extensions, requests):
    """Return a private object for review and separate pinning, without admitting an attempt."""
    require(
        is_hash(commit)
        and is_hash(release)
        and sha(private / "release" / commit / "files.sha256") == release,
        "wrong release",
    )
    scored(packet, operation, packet_pin)
    require(
        read(private / "locks/phase-c" / (digest(operation) + ".json")) == operation,
        "different finalist operation",
    )
    require(
        sha(private / "results/score-finalists/complete.json") == packet["receipt"]
        and digest(read(private / "results/score-finalists/index.json"))
        == packet["worker_index_sha256"],
        "different completed scoring packet",
    )
    ticket = dict(
        version=VERSION,
        source=identity("research"),
        commit=commit,
        release=release,
        result=packet,
        result_sha256=packet_pin,
        operation=operation,
        layouts=layouts,
        extensions=extensions,
        cycle_plan=cycle_plan(layouts, extensions),
        recipes={},
        attempts={},
        minutes={},
        cursors={},
        profiles={},
        scores={},
    )
    root = private / "results"
    require(requests, "empty review")
    for config, minutes in requests:
        recipe = Recipe(**config)
        rid = recipe.id
        require(
            rid not in ticket["recipes"] and recipe.cycle == len(layouts),
            "unexpected cycle or duplicate",
        )
        ticket["recipes"][rid] = digest(asdict(recipe))
        ticket["minutes"][rid] = minutes
        prior = sorted((private / "ledger" / rid).glob("*/request.json"))
        ticket["attempts"][rid] = f"{len(prior)+1:03d}"
        if prior:
            ticket["cursors"][rid] = digest(read(root / rid / "latest.json"))
        if recipe.steps > 120:
            ticket["profiles"][rid] = digest(audit.profiles([root / rid], 16384)["profiles"][0])
        needed = ["A4", "A2"] if recipe.arm == "A5" else []
        screens = [Recipe(**design(arm, cycle=recipe.cycle)) for arm in needed]
        if recipe.steps == 2048:
            screens.append(Recipe(**design(recipe.arm, 512, recipe.repair, recipe.cycle)))
        for screen in screens:
            ticket["scores"][screen.id] = digest(endpoint(root / screen.id, screen))
        preflight(recipe, root, ticket)
    return ticket
