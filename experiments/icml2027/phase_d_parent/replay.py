"""Read-only, independently pinned admission and checkpoint replay for the six parents."""

import math
from pathlib import Path

from data import check, bundle_path, bundles, read, sha
from evaluation.long_context import digest, is_hash
from finalist_dev.records import _json
from long_training import contract as c, evidence as ev
from long_training.__main__ import verify_optimizer
from ops import controller as ops
from training import audit, config

from .roster import ROLES, SEEDS, spec_for


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _bound(lock, record, expected):
    check(
        is_hash(expected) and digest(record) == expected and record["lock"] == digest(lock),
        "uncommitted observation or lock",
    )


def _pin(meta, target):
    found = [step for key, step in meta["cost_steps"].items() if float(key) == target]
    check(
        len(found) == 1
        and type(found[0]) is int
        and 1 <= found[0] <= meta["step"]
        and found[0] in meta["pins"],
        "missing registered crossing",
    )
    return found[0]


def _checkpoint(lock, releases, run, out, step, pin, release):
    """Read the real model receipt in its original stage directory, never stage copies."""
    spec = spec_for(lock, run)
    recipe = config.Recipe(**spec["config"])
    owner = lock["owners"][run]
    model = lock["models"][owner["role"]]
    check(
        type(step) is int
        and 1 <= step <= len(config.STEPS)
        and is_hash(pin)
        and is_hash(release),
        "invalid checkpoint request",
    )
    meta = audit.receipt(out, step)
    check(
        meta["sha256"] == pin
        and meta["recipe"] == recipe.fixed()
        and meta["seed"] == owner["seed"]
        and meta["world"] == c.WORLD
        and meta["source"] == model["source"]
        and digest(meta["config"]) == model["config_sha256"]
        and meta["release_sha256"] == release
        and meta["long_dev"] == config.LONG_DEV
        and meta["inventory"] == config.INVENTORY
        and meta["screen"] == releases["screen"]
        and meta["annotations"]
        == (config.LINKS if meta["config"]["supervision"] in ("both", "evidence") else None)
        and _positive(meta["hours"])
        and set(recipe.pin_steps) <= set(meta["pins"])
        and all(
            _pin(meta, float(h)) == v and float(h) in recipe.pin_hours
            for h, v in meta["cost_steps"].items()
        )
        and meta["data"]
        == {
            name: releases[name]
            for start, *_ in bundles()
            if start <= step
            for name in [bundle_path(Path("."), start).name]
        },
        "changed recipe, release, cost, dose or data frontier",
    )
    verify_optimizer(out, recipe, step)
    return meta


def parent(lock, releases, run, out, checkpoint):
    """A valid pause can resume, a valid terminal gate can be handed to long_training."""
    check(out.name == run and out.resolve() == out and is_hash(checkpoint), "wrong parent path")
    cursor = read(out / "latest.json")
    step = cursor["step"]
    check(
        type(step) is int
        and 1 <= step <= c.BASE
        and cursor == dict(step=step, file=f"step-{step:06d}.pt", sha256=checkpoint),
        "wrong parent cursor",
    )
    state = _checkpoint(lock, releases, run, out, step, checkpoint, lock["release_sha256"])
    launch = audit.metadata(out)
    recipe = config.Recipe(**spec_for(lock, run)["config"])
    model = lock["models"][lock["owners"][run]["role"]]
    check(
        launch["requested"] == c.BASE
        and launch["params"] == model["parameters"]
        and (launch["teacher_params"] > 0) == bool(recipe.teacher_sha256)
        and all(
            launch[k] == state[k]
            for k in (
                "config",
                "recipe",
                "seed",
                "world",
                "source",
                "release_sha256",
                "inventory",
                "screen",
                "long_dev",
                "annotations",
            )
        )
        and not state.get("pending")
        and "long_execution" not in state,
        "not a fresh Phase D parent",
    )
    status = (out / "status").read_text().strip()
    if step < c.BASE:
        check(status == "paused at checkpoint" and not state.get("blocked"), "unclean pause")
    else:
        check(
            (status == "complete" and not state.get("blocked"))
            or (status == "held at development gate" and state.get("blocked") == step),
            "wrong terminal state",
        )

    ev.timeline(out, step, recipe)
    with (out / "training.jsonl").open("rb") as f:
        hours = []
        for i, line in enumerate(f, 1):
            row = _json(line)
            hours.append(row["hours"])
            check(
                i <= step
                and row["packed"] == (recipe.policy if i < c.BASE else None)
                and math.isclose(row["seconds"] * row["throughput"], row["batch"] * row["width"]),
                "changed 16K timeline",
            )
        check(i == step and row["hours"] == state["hours"], "wrong training hours")
    with (out / "cost.jsonl").open("rb") as f:
        charge = 0.0
        updates = 0
        published = set()
        restored = []
        last = None
        for line in f:
            last = _json(line)
            check(
                line.endswith(b"\n") and _positive(last["hours"]) and last["hours"] >= charge,
                "invalid charge record",
            )
            charge = last["hours"]
            if last["event"] == "update":
                updates += 1
                check(
                    updates <= step and last["step"] == updates and charge >= hours[updates - 1],
                    "wrong billed update",
                )
            if last["event"] == "checkpoint":
                check(last["step"] == updates, "charge without update")
                published.add(updates)
            if last["event"] == "restored":
                check(last["step"] in published, "uncommitted restore")
                restored.append(last["step"])
    check(
        last
        and last["event"] == "exit"
        and last["step"] == step
        and charge >= state["hours"]
        and updates == step
        and step in published
        and all(i in restored for i in (1, 2) if i <= step),
        "unverified exit or restore",
    )
    if step >= 2:
        work = ev.read_replay(out, state, 0)
        cfg = state["config"]
        if cfg.get("retrieval", "none") != "none" and cfg.get("correction") in (
            "surviving",
            "subtract",
        ):
            for rank in work["workers"]:
                mass = rank["mass_audit"]
                check(
                    mass["coordinates"] > 0
                    and mass["eps_multiple"] == 16
                    and mass["flagged"] == mass["nonfinite"] == mass["nonpositive"] == 0,
                    "unsafe memory audit",
                )
    if step >= 120:
        ev.verify_profile(out, state, recipe, 0)
    for i in {k for k in state["pins"] if k <= step}:
        point = audit.receipt(out, i)
        check(
            i in published
            and point["recipe"] == state["recipe"]
            and point["release_sha256"] == state["release_sha256"]
            and point["hours"] == hours[i - 1],
            "missing protected payload",
        )
    # Crossings are sampled before development. Post-development logs can reach
    # the target one update before the saved cost pin. Never interpolate a pin.
    for target in recipe.pin_hours:
        index = next((i for i, h in enumerate(hours, 1) if h >= target), None)
        if index is None:
            check(not any(float(key) == target for key in state["cost_steps"]), "early cost pin")
        elif index < step or any(float(key) == target for key in state["cost_steps"]):
            i = _pin(state, target)
            check(
                index <= i <= index + 1 and _pin(audit.receipt(out, i), target) == i,
                "changed cost crossing",
            )
    if step == c.BASE:
        start, finish = (read(out / f"dev-{i}.json") for i in (128, step))
        ev.verify_development(recipe, start, 16384)
        passed = ev.verify_development(recipe, finish, 16384).gate(finish, start)
        check(
            finish["promotion"] is passed
            and passed == (status == "complete")
            and finish["hours"] == state["hours"]
            and row["dev"] == finish["causal"],
            "16K gate",
        )
        if passed:
            c.parent_plan(out, checkpoint, {"mode": "stream"})
    return dict(
        run=run,
        step=step,
        positions=c.TOKENS[step],
        status=status,
        checkpoint=checkpoint,
        resume=step < c.BASE,
        eligible_65k=status == "complete",
        trainer_gpu_hours=charge,
        cost_steps=state["cost_steps"],
        ledger_sha256=sha(out / "cost.jsonl"),
        history_sha256=sha(out / "training.jsonl"),
    )


def admission(lock, releases, witness, *, expected, results):
    """Recheck an externally supplied, time-specific account snapshot. Never call a service."""
    _bound(lock, witness, expected)
    spec = witness["spec"]
    run = ops.validate_spec(spec)
    check(spec == spec_for(lock, run), "different registered parent")
    snapshot = witness["account"]
    costs = snapshot["charged_and_reserved"]
    check(
        type(snapshot["committed"]) is int
        and 0 <= snapshot["committed"] <= ops.CAP
        and costs.keys() == ops.PHASE_HOURS.keys()
        and all(ev.finite(v) for v in costs.values())
        and all(s["status"] in ops.ACTIVE + ops.TERMINAL for s in snapshot["states"].values()),
        "invalid operations snapshot",
    )
    ops.eligible(snapshot, spec)
    # Attempts come from an independently reviewed, complete confirmation-phase inventory.
    attempts = witness["confirmation_attempts"]
    seen = {}
    declared = set()
    for a in attempts:
        rid = a["id"]
        check(
            a["spec"] == spec_for(lock, rid)
            and a["commit"] == lock["commit"]
            and a["release"] == lock["release_sha256"]
            and a["index"] == seen.get(rid, 0) + 1,
            "changed attempt identity",
        )
        key = f'{rid}/{a["index"]:03d}'
        if rid in seen:
            check(
                snapshot["states"][f"{rid}/{seen[rid]:03d}"]["status"] == "job_succeeded",
                "attempt after failed parent",
            )
        declared.add(key)
        check(snapshot["states"][key]["status"] == a["status"], "attempt status mismatch")
        seen[rid] = a["index"]
    check(
        {k for k in snapshot["states"] if k.split("/")[0] in lock["owners"]} == declared
        and len(seen) <= 6,
        "incomplete Phase D attempt register",
    )
    restart = run in seen
    out = results / run
    if restart:
        check(
            snapshot["states"][f"{run}/{seen[run]:03d}"]["status"] == "job_succeeded",
            "previous attempt not clean",
        )
        prior = parent(lock, releases, run, out, witness["checkpoint"])
        check(prior["resume"], "completed or held parent")
    else:
        check(witness["checkpoint"] is None and not out.exists(), "untracked prior run")
        prior = None
    # Keep room for the unstarted parents plus later widths. Prior running reservations
    # are already included in the accounting snapshot.
    still_due = sum(
        v["minutes"] for v in lock["approved"] if v["id"] not in seen or v["id"] == run
    )
    remaining = still_due * c.WORLD / 60 + lock["resource_envelope"]["later_gpu_hours"]
    check(
        costs["confirmation"] + remaining <= ops.PHASE_HOURS["confirmation"]
        and sum(costs.values()) + remaining <= sum(ops.PHASE_HOURS.values()),
        "confirmation plan no longer fits",
    )
    return dict(
        id=run,
        attempt=seen.get(run, 0) + 1,
        restart=restart,
        prior=prior,
        reserved_gpu_hours=remaining,
        live_account_recheck_required=True,
    )


def _home(roots, run, step):
    stage = config.STEPS[step - 1][0]
    key = ("parent16", "parent65", "staged")[min(stage, 2)]
    home = roots[key] / run
    check(home.resolve() == home, "redirected crossing")
    return home, key


def crossing(lock, releases, witness, *, expected, roots):
    """Equivalent to training.audit.match across separately committed stage directories."""
    _bound(lock, witness, expected)
    seed = witness["seed"]
    check(
        type(seed) is int and seed in SEEDS and set(witness["arms"]) == set(ROLES),
        "unregistered seed or arm",
    )
    target, tol = lock["trainer_hours"], lock["hour_tolerance"]
    pair = None
    rows = []
    for role in ROLES:
        (run,) = [k for k, v in lock["owners"].items() if v["seed"] == seed and v["role"] == role]
        arm = witness["arms"][role]
        end = arm["step"]
        check(
            type(end) is int
            and 1 <= end <= config.ENDS[-1]
            and arm["release"]["parent16"] == lock["release_sha256"],
            "wrong terminal identity",
        )
        home, key = _home(roots, run, end)
        terminal = _checkpoint(lock, releases, run, home, end, arm["sha256"], arm["release"][key])
        step = _pin(terminal, target)
        owner, key = _home(roots, run, step)
        point = _checkpoint(
            lock, releases, run, owner, step, arm["crossing_sha256"], arm["release"][key]
        )
        check(
            _pin(point, target) == step
            and target <= point["hours"] <= terminal["hours"]
            and (step < end or arm["sha256"] == arm["crossing_sha256"]),
            "changed authoritative crossing",
        )
        if step > c.BASE:
            check(point["long_execution"] == terminal["long_execution"], "changed 65K lineage")
        if step > c.LAST:
            idx = str(config.STEPS[step - 1][0])
            check(
                point["preflight_sha256"] == terminal["preflight_sha256"]
                and point["stage_plans"][idx] == terminal["stage_plans"][idx],
                "different staged continuation",
            )
        stage = config.STEPS[step - 1][0]
        identity = (stage, seed, point["world"], point["release_sha256"], point["screen"])
        check(pair is None or pair == identity, "different stage, seed, release or trainer")
        pair = identity
        rows.append(
            dict(
                id=run,
                step=step,
                stage=stage,
                positions=point["tokens"],
                hours=point["hours"],
                sha256=point["sha256"],
            )
        )
    drift = max(r["hours"] for r in rows) / target - 1
    return dict(
        requested_trainer_hours=target,
        within_tolerance=drift <= tol,
        max_relative_overshoot=drift,
        tolerance=tol,
        checkpoints=rows,
    )
