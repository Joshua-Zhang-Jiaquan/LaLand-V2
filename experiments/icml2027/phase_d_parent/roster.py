"""Propose an operations lock only from an independently committed, case-free intent."""

from dataclasses import asdict
from hashlib import sha256
import math
from pathlib import Path
import re

import torch
from data import check, sha
from analysis_dev import screens
from campaign import matrix, anchor
from confirmation import contract, selection, stages
from evaluation import controls, development, decision
from evaluation.long_context import digest, is_hash
from finalist_dev import bridge, reports
from long_training import contract as c
from ops import controller as ops
from training import config

VERSION = "phase-d-parents-v1"
# Canonical JSON of the public development decisions in a6a18054ff59.
OBJECTIVES = "3f2a9c4f4d34c4005258dda1cf97f0c2f1def51294ede4a09e4ad36c2200872c"
ANCHOR = "0434d45be8aa7f8794a2a174a6f6bea23305d16d080dc3431549be71482a0a40"
FROZEN = "7c79969078f4b3b5c854aa81a49a50c33681c3a1c92ee92d878fada79a153268"
SEEDS = decision.SEEDS["confirmation"]
ROLES = contract.ROLES


def dependencies(root):
    groups = (
        "confirmation",
        "campaign",
        "ops",
        "finalist_dev",
        "training",
        "analysis_dev",
        "long_training",
        "architecture",
        "controls",
        "evaluation",
    )
    files = [p for name in groups for p in (root / name).glob("*.py")]
    files.extend(
        root / "../hl-block200" / f"{n}.py" for n in ("data", "model", "links", "evaluate")
    )
    files.append(root / "ops/worker.sh")
    return {str(p.relative_to(root)): sha(p) for p in files}


def release_manifest(settings):
    """Bind the submitted worker bytes in addition to this reviewer's checkout."""
    text = settings["manifest"]
    check(
        type(text) is str
        and text.endswith("\n")
        and sha256(text.encode()).hexdigest() == settings["release_sha256"],
        "release digest",
    )
    files = {}
    for line in text.splitlines():
        pin, sep, name = line.partition("  ")
        check(
            is_hash(pin)
            and sep
            and name not in files
            and ".." not in name.split("/")
            and "tests" not in name.split("/")
            and str(Path(name)) == name
            and re.fullmatch(
                r"experiments/(hl-block200|icml2027)/[A-Za-z0-9_./-]+\.(py|sh|json)", name
            ),
            "invalid release entry",
        )
        files[name] = pin
    root = Path(__file__).resolve().parents[1]
    required = {
        str((root / k).resolve().relative_to(root.parents[1])): v
        for k, v in dependencies(root).items()
    }
    check(all(files.get(k) == v for k, v in required.items()), "changed parent worker manifest")
    # Refuse injected modules under any frozen Python package.
    packages = {str(Path(k).parent) for k in required if k.startswith("experiments/icml2027/")}
    check(
        all(
            k in required
            for k in files
            if k.endswith(".py") and any(k.startswith(d + "/") for d in packages)
        ),
        "unexpected worker module",
    )


def source():
    """Require the same executable dependencies even on a git-free machine."""
    c.check_tree()
    c.schedule_guard()
    root = Path(__file__).resolve().parents[1]
    check(
        digest(dependencies(root)) == FROZEN,
        "changed a6a18054 parent dependencies",
    )
    for mod in (ops, matrix, anchor, screens, bridge, reports, contract, selection, c):
        check(
            Path(mod.__file__).resolve()
            == root.joinpath(*mod.__name__.split(".")).with_suffix(".py"),
            "mixed reviewer source",
        )
    return digest({p.name: sha(p) for p in Path(__file__).parent.glob("*.py")})


def order_id(seed):
    """Same physical schedule for a pair, with the corruption seed in the order commitment."""
    check(type(seed) is int and seed in SEEDS, "not a confirmation seed")
    return digest([config.INVENTORY, stages.schedule_id(), seed])


def development_pair(packet, intent):
    objective, chosen = packet["objectives"], packet["anchor"]
    check(
        digest(objective) == OBJECTIVES and digest(chosen) == ANCHOR,
        "changed public development choice",
    )
    loss = matrix.check_objective(objective)
    check(
        loss == screens.SUBJECT
        and chosen["anchor"] == anchor.choose(chosen["rows"]) == "17-lexical"
        and chosen["diagnostic_only"] is False,
        "unapproved routing anchor",
    )
    catalog = matrix.catalog(chosen["anchor"])
    nominees = packet["nominees"]
    shortlist = nominees["shortlist"]
    bridge._lock(shortlist, intent["shortlist"])
    ranking = selection.score(nominees, expected_sha256=intent["shortlist"])
    check(
        ranking["matched_hours"]
        and digest(ranking) == intent["selection"]
        and all(intent[role] == ranking["selected"][role] for role in ROLES)
        and reports.order_id(packet["releases"]) == shortlist["order"],
        "uncommitted, tied or unmatched finalist selection",
    )
    roster = shortlist["screens"]
    names = {f"s{label}-s42": label for label in catalog}
    legacy = {f"obj-{name}-s42": pin for name, pin in objective["checkpoints"].items()}
    check(
        len(roster) == 38
        and set(roster) == names.keys() | legacy.keys()
        and set(shortlist["finalists"]) <= names.keys(),
        "missing or unregistered screen",
    )
    for name, pin in legacy.items():
        row = roster[name]
        check(row["status"] == "complete" and row["checkpoint"] == pin, "objective lineage")
    for name, label in names.items():
        row = roster[name]
        cfg = matrix.experiment(label, catalog[label], loss)["config"]
        variant = reports.variant(config.Recipe(**cfg).fixed())
        check(
            row["variant"] == variant
            and row["release"] == screens.screen_origin(label, catalog[label])[1],
            "changed registered screen variant",
        )
        if name in shortlist["finalists"]:
            check(
                row["id"] == name
                and row["source"] == screens.TRAINERS[cfg["model"]]
                and row["order"] == shortlist["order"]
                and row["inventory"] == config.INVENTORY
                and row["teacher"] == cfg.get("teacher_sha256")
                and row["rounds"] == catalog[label].get("rounds", 1),
                "changed finalist identity",
            )
    pair = {}
    for role in ROLES:
        winners = [n for n in shortlist["finalists"] if roster[n]["variant"] == intent[role]]
        check(len(winners) == 1, "missing nominated finalist")
        name = winners[0]
        row, result = roster[name], nominees["results"][name]
        check(
            result["status"] == "complete"
            and row["qualified"] is True
            and all(result[k]["teacher_hours"] == row["teacher_hours"] for k in decision.BASES)
            and (row["teacher_hours"] > 0 if row["teacher"] else row["teacher_hours"] == 0),
            "teacher charge or nomination mismatch",
        )
        pair[role] = dict(
            label=names[name],
            architecture=catalog[names[name]],
            objective=loss,
            teacher=row["teacher"],
            teacher_hours=row["teacher_hours"],
        )
    return pair


def model_spec(spec):
    """No model payloads. Build the actual topology on the meta device."""
    recipe = config.Recipe(**spec["config"])
    with torch.device("meta"):
        model = recipe.build()
    count = sum(p.numel() for p in model.parameters())
    check(abs(count / 199635840 - 1) <= 0.02, "outside 200M band")
    region = (
        controls._metric(model.cfg.family)
        if recipe.model == "controls"
        else development._region_metric(model)
    )
    return dict(
        source=config.identity(recipe.model),
        parameters=count,
        rounds=recipe.architecture.get("rounds", 1),
        decoder=model.cfg.decoder,
        region_metric=region,
    ), digest(asdict(model.cfg))


def parent_spec(winner, seed, minutes, hours):
    spec = matrix.experiment(
        winner["label"],
        winner["architecture"],
        winner["objective"],
        phase="confirmation",
        size="200m",
        seed=seed,
    )
    cfg = spec["config"]
    check(
        cfg["steps"] == 11778 and cfg["pin_hours"] == [1.0] and cfg["pin_steps"] == [128, 512],
        "unexpected campaign defaults",
    )
    # Keep 1.0, add the prospectively registered trainer crossing, never subtract teacher prep.
    cfg.update(steps=c.BASE, pin_hours=sorted({1.0, hours}))
    spec["minutes"] = minutes
    ops.validate_spec(spec)
    check(
        ops.train_module(spec) == ("ops.latent_train" if winner["teacher"] else "training.train"),
        "teacher adapter mismatch",
    )
    return spec


def budget(settings, target):
    check(
        set(settings) == {"commit", "release_sha256", "manifest", "minutes", "later_gpu_hours"}
        and type(settings["commit"]) is str
        and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", settings["commit"])
        and is_hash(settings["release_sha256"])
        and set(settings["minutes"]) == set(ROLES),
        "missing common launch identity",
    )
    release_manifest(settings)
    minutes = settings["minutes"]
    later = settings["later_gpu_hours"]
    check(
        all(type(m) is int and 15 <= m <= 2880 for m in minutes.values())
        and type(later) in (int, float)
        and math.isfinite(later)
        and later > 0,
        "unregistered resource envelope",
    )
    reserved = len(SEEDS) * sum(minutes.values()) * c.WORLD / 60
    limit = ops.PHASE_HOURS["confirmation"]
    check(max(reserved + later, 6 * target) <= limit == 2400, "phase budget exhausted")
    return dict(
        initial_parent_gpu_hours=reserved,
        later_gpu_hours=later,
        confirmation_limit=limit,
        global_limit=sum(ops.PHASE_HOURS.values()),
        gpu_cap=ops.CAP,
    )


def proposed(packet, *, registered, expected):
    """Returns a new proposal. Live admission still needs independently reviewed bytes."""
    check(
        is_hash(expected)
        and digest(packet) == expected
        and set(packet)
        == {"protocol", "intent", "nominees", "objectives", "anchor", "releases", "operations"}
        and packet["protocol"] == VERSION,
        "changed registration packet",
    )
    intent = packet["intent"]
    check(
        not set(contract.PRIVATE_PINS).intersection(intent)
        and intent["stage"] == "confirmation"
        and contract.verify_intent(intent, registered=registered) == SEEDS,
        "fresh 200M public registration required",
    )
    reviewer = source()
    ops_plan = packet["operations"]
    funds = budget(ops_plan, intent["trainer_hours"])
    pair = development_pair(packet, intent)
    approved = []
    models = {}
    owners = {}
    for role, winner in pair.items():
        for seed in SEEDS:
            spec = parent_spec(winner, seed, ops_plan["minutes"][role], intent["trainer_hours"])
            cfg = config.Recipe(**spec["config"])
            if role not in models:
                detail, cfg_digest = model_spec(spec)
                check(
                    detail == intent["models"][role]
                    and detail["source"] == screens.TRAINERS[cfg.model],
                    "wrong model registration",
                )
                models[role] = dict(
                    **detail,
                    config_sha256=cfg_digest,
                    teacher=winner["teacher"],
                    teacher_hours=winner["teacher_hours"],
                )
            run = intent["runs"][str(seed)]
            check(
                spec["id"] == run[role]
                and run["order"] == order_id(seed)
                and reports.variant(cfg.fixed()) == intent[role],
                "wrong paired seed, ID or recipe",
            )
            owners[spec["id"]] = dict(
                role=role, seed=seed, order=run["order"], variant=intent[role]
            )
            approved.append(spec)
    check(len(owners) == len(approved) == 6, "incomplete roster")
    teachers = {v["teacher"]: v["teacher_hours"] for v in models.values() if v["teacher"]}
    return dict(
        protocol=VERSION,
        commit=ops_plan["commit"],
        approved=approved,
        release_sha256=ops_plan["release_sha256"],
        reviewer=reviewer,
        dependencies=FROZEN,
        intent=registered,
        registration=expected,
        selection=intent["selection"],
        owners=owners,
        models=models,
        qualification=pair,
        clock=intent["clock"],
        trainer_hours=intent["trainer_hours"],
        hour_tolerance=intent["hour_tolerance"],
        resource_envelope=funds,
        teacher_preparation=teachers,
        review_required=True,
    )


def verify(packet, lock, *, registered, expected, approved):
    check(
        is_hash(approved)
        and digest(lock) == approved
        and lock == proposed(packet, registered=registered, expected=expected),
        "unapproved roster or changed lock",
    )
    return lock


def spec_for(lock, name):
    specs = [v for v in lock["approved"] if v["id"] == name]
    check(len(specs) == 1 and name in lock["owners"], "unregistered parent")
    return specs[0]
