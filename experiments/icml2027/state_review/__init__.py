"""Offline training review for fixed-read predictive-state experiments.

Rebuild the host/worker ticket and the complete developmental history.
No scheduler access, job dispatch, permission change, or ledger writes.
"""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
import shlex
from pathlib import Path

from campaign.matrix import TEACHER, TEACHER_DIGEST
from confirmation_training.binding import bind
from cycle_four import replay, train as common
from cycle_four_audit import gates
from data import check, sha
from evaluation.long_context import digest, is_hash
from ops import controller as ops
from state_loop import layout, recipe, train
from state_score import checkpoint
import stage_account as ledger
from training import audit, config

from state_mount import verify as mount

STOPS = recipe.schedule.STOPS
PARAMETERS = (200_693_443, 200_527_043)
inspect_gate = bind(gates.audit, campaign=recipe, layout=layout)


def cost_context(private):
    """Reconcile the closed comparison before considering a fresh 10B curriculum."""
    items = ledger.collect(private, ["11"] * 4)
    rows, charged, active = ledger.calculate(items)
    credited = math.fsum(x["eligible"] for x in rows.values())
    check(
        not any(active.values())
        and set(rows) == set(ledger.ARMS)
        and all(x["stop"] == STOPS[-1] for x in rows.values())
        and credited >= recipe.schedule.MINIMUM_HOURS,
        "previous four-reader comparison is incomplete",
    )
    for arm, record in rows.items():
        last = ledger.meta(arm, STOPS[-1])
        check(
            last["reported_gate"] is True
            and last["positions"] == recipe.schedule.TARGET
            and last["checkpoint"] == record["checkpoint"],
            "missing successful final evidence",
        )
    return dict(
        receipts=digest(items),
        credited=credited,
        checkpoints={k: v["checkpoint"] for k, v in rows.items()},
        charged=charged,
    )


def gate_chain(out, step, ticket, expected, *, prefixes=None):
    """Bind all past primary decisions and both additional 131K checks."""
    previous = None
    positions = []
    for n in gates.STOPS:
        if n > step:
            break
        item = inspect_gate(out, n, ticket=ticket, expected=expected, parent=previous)
        check(
            item["through"] == n
            and is_hash(item["chain"])
            and item["passed"] is (None if n == 128 else True),
            "blocked development result",
        )
        positions.append(n)
        previous = item["chain"]
        if prefixes is not None:
            prefixes[n] = previous
    return dict(steps=positions, chain=previous)


def target(step):
    check(
        type(step) is int and (step == 0 or STOPS[0] <= step < STOPS[-1]),
        "unqualified or completed cursor",
    )
    return next(k for k in STOPS if k > step)


def plan(arm, stop, minutes, context, previous=None):
    """Construct one private proposal. This function alone does not check the files."""
    cfg = recipe.design(arm, stop)
    spec = recipe.spec_for(cfg, minutes)
    rid = recipe.validate(spec)
    step = previous["step"] if previous is not None else 0
    check(stop == target(step), "skipped or stale stop")
    check(
        set(context)
        == {
            "commit",
            "release",
            "source",
            "prior",
            "billing",
            "teacher",
            "teacher_sidecar",
        }
        and all(is_hash(v) for v in context.values())
        and context["teacher"] == cfg["teacher_sha256"] == TEACHER_DIGEST
        and context["teacher_sidecar"] == mount.SIDECAR
        and context["billing"] == ledger.PROJECT,
        "unverified release or teacher",
    )
    count = 0
    if previous is not None:
        count = previous["attempts"]
        check(
            step >= STOPS[0]
            and previous["arm"] == arm
            and previous["id"] == rid
            and previous["context"] == digest(context)
            and previous["status"] in ("complete", "paused at checkpoint")
            and previous["positions"] == replay.TOKENS[step]
            and previous["passed"] is (previous["status"] == "complete")
            and (previous["status"] != "complete" or step in STOPS)
            and 0 < previous["update_hours"] <= previous["scheduler_hours"] < math.inf
            and type(count) is int
            and 1 <= count < 999
            and all(
                is_hash(previous[k])
                for k in ("cursor", "profile", "score", "archive", "evidence")
            )
            and (
                is_hash(previous.get("canonical"))
                if step >= config.ENDS[0]
                else previous.get("canonical") is None
            )
            and previous["gates"]["steps"] == [k for k in gates.STOPS if k <= step]
            and (
                is_hash(previous["gates"]["chain"])
                if step >= 128
                else previous["gates"]["chain"] is None
            ),
            "wrong continuation proof",
        )
    ticket = dict(
        **context,
        version=recipe.VERSION,
        panel=layout.PANEL,
        cases=layout.CASES,
        suffixes=layout.SUFFIXES,
        seed=42,
        target_positions=recipe.schedule.TARGET,
        minimum_hours=recipe.schedule.MINIMUM_HOURS,
        attempts={rid: f"{count+1:03d}"},
        recipes={rid: digest(cfg)},
        minutes={rid: minutes},
        cursors={},
        profiles={},
        scores={},
        canonical={},
        history={},
    )
    if previous:
        for field, name in (
            ("cursors", "cursor"),
            ("profiles", "profile"),
            ("scores", "score"),
            ("canonical", "canonical"),
        ):
            if previous[name] is not None:
                ticket[field][rid] = previous[name]
        ticket["history"][rid] = deepcopy(previous)
    return dict(ticket=ticket, review=digest(ticket), configs={rid: cfg})


def reviewed_command(root, remote, pilot, commit, pin):
    """Independently reconstruct the submission without running the staging code."""
    check(root == mount.shared(pilot), "wrong worker volume")
    return shlex.join(
        [
            "bash",
            str(root / "release" / commit / mount.ICML / "state_mount/worker.sh"),
            str(remote),
            str(root),
            str(pilot),
            pin,
        ]
    )


def history(private, root, rid, context, *, pilot):
    """Check worker copies, prior requests and successful closures. Return no job IDs."""
    base = private / "ledger" / rid
    if not os.path.lexists(base):
        return None
    mount.directory(base)
    entries = sorted(base.iterdir())
    check(
        [p.name for p in entries] == [f"{i+1:03d}" for i in range(len(entries))]
        and entries,
        "missing attempt",
    )
    used = set()
    stamps = []
    total_ms = 0
    past = []
    horizons = []
    for path in entries:
        remote = root / "ledger" / rid / path.name
        mount.directory(path)
        mount.directory(remote)
        manifest = mount.read(path / "manifest.json")
        spec = mount.read(path / "spec.json", manifest["spec"])
        cfg = mount.read(path / "config.json")
        request = mount.read(path / "request.json")
        receipt = mount.read(path / "receipt.json")
        closed = mount.read(path / "closed.json")
        pin = manifest["iterative_review"]
        check(is_hash(pin), "unbound review")
        relative = Path("locks") / recipe.VERSION / (pin + ".json")
        ticket = mount.read(private / relative)
        check(
            all(
                sha(mount.regular(remote / f)) == sha(mount.regular(path / f))
                for f in mount.FILES
            )
            and mount.read(root / relative) == ticket
            and digest(ticket) == pin
            and recipe.validate(spec) == rid
            and cfg == spec["config"]
            and all(ticket[k] == v for k, v in context.items())
            and ticket["version"] == recipe.VERSION
            and ticket["cases"] == layout.CASES
            and ticket["suffixes"] == layout.SUFFIXES
            and ticket["attempts"][rid] == path.name
            and ticket["recipes"][rid] == digest(cfg)
            and ticket["minutes"][rid] == spec["minutes"]
            and manifest["commit"] == context["commit"]
            and manifest["release"] == context["release"]
            and manifest["inputs"] == {TEACHER: TEACHER_DIGEST}
            and manifest["phase"] == spec["phase"]
            and manifest["name"] == rid + "/" + path.name,
            "inconsistent training records",
        )
        prior = None
        if not stamps:
            origin = (ticket, pin)
        else:
            prior = ticket["history"][rid]
            check(
                prior["archive"] == digest(stamps)
                and prior["attempts"] == len(stamps)
                and prior["step"] > (past[-1]["step"] if past else 0)
                and prior["update_hours"] > (past[-1]["update_hours"] if past else 0)
                and (
                    prior["step"] == through
                    if prior["status"] == "complete"
                    else prior["step"] < through and target(prior["step"]) == through
                )
                and prior["scheduler_hours"] == total_ms / 450000,
                "missing or altered prior history",
            )
            past.append(prior)
        rebuilt = plan(cfg["arm"], cfg["steps"], spec["minutes"], context, prior)
        check(
            rebuilt["review"] == pin and rebuilt["ticket"] == ticket,
            "inconsistent proposal",
        )
        through = cfg["steps"]
        horizons.append(through)
        elapsed = int(closed["running_time_ms"])
        jid = receipt["job_id"]
        check(
            isinstance(jid, str)
            and jid
            and jid not in used
            and closed["job_id"] == jid
            and request["command"]
            == reviewed_command(
                root, remote, pilot, context["commit"], sha(path / "manifest.json")
            )
            and all(
                receipt[key] == request[key]
                for key in (
                    "command",
                    "name",
                    "project_id",
                    "workspace_id",
                    "logic_compute_group_id",
                )
            )
            and int(receipt["max_running_time_ms"]) == 60000 * spec["minutes"]
            and str(receipt["task_priority"]) == "4"
            and closed["status"] == "job_succeeded"
            and 0 < elapsed <= 60000 * spec["minutes"]
            and mount.regular(remote / "exit").read_text().split()[0] == "0"
            and request["name"] == f"laland-v2-ic27-{rid}-{path.name}"
            and int(request["max_running_time_ms"]) == 60000 * spec["minutes"]
            and hashlib.sha256(request["project_id"].encode()).hexdigest()
            == context["billing"]
            and str(request["task_priority"]) == "4"
            and len(request["framework_config"])
            == request["framework_config"][0]["instance_count"]
            == 1,
            "unverified terminal job or billing",
        )
        used.add(jid)
        total_ms += elapsed
        stamps.append(digest((manifest, ticket, request, receipt, closed)))
    return dict(
        origin=origin,
        past=past,
        horizons=horizons,
        archive=digest(stamps),
        attempts=len(stamps),
        paid=total_ms / 450000,
        through=through,
    )


def width_at(step):
    completed = max(first for first in config.STARTS if first + 119 <= step)
    return str(config.STEPS[completed - 1][1])


def validate_prefixes(
    out, archive, rows, side, prefixes, canonical, latest_profile, credit
):
    """Reopen prior pins even if an earlier unpinned payload has since been pruned."""
    import state_profiles
    import state_trace

    last = len(rows)
    check(len(archive["horizons"]) == len(archive["past"]) + 1, "wrong stage history")
    profiles = state_profiles.verify(out, step=last, replays=side["replays"])
    check(profiles[width_at(last)] == latest_profile, "changed hardware profile")
    evidence = None
    start = 0
    before = 0.0
    cursor = None
    for stop, prior in zip(archive["horizons"], [*archive["past"], None], strict=True):
        end = prior["step"] if prior else last
        hours = prior["update_hours"] if prior else credit
        check(
            start < end <= stop
            and before < hours
            and (stop == STOPS[0] if start == 0 else target(start) == stop)
            and recipe.schedule.counted_hours(rows[:end]) == hours,
            "no forward progress or changed update evidence",
        )
        trace = None
        if start:
            trace = state_trace.verify(
                out, start=start, stop=stop, end=end, cursor_pin=cursor
            )
            check(is_hash(trace), "missing restart receipt")
        name = f"step-{end:06d}"
        record = mount.read(out / (name + ".json"))
        check(
            record["step"] == end
            and is_hash(record["sha256"])
            and record["tokens"] == replay.TOKENS[end]
            and record["hours"] == rows[end - 1]["hours"],
            "wrong stage receipt",
        )
        cursor = digest(dict(step=end, file=name + ".pt", sha256=record["sha256"]))
        boundary = max((k for k in prefixes if k <= end), default=None)
        gate = prefixes.get(boundary)
        profile = profiles[width_at(end)]
        dev = digest(mount.read(out / f"dev-{replay.last_milestone(end)}.json"))
        anchor = canonical if end >= config.ENDS[0] else None
        evidence = digest(
            (evidence, stop, trace, rows[start:end], record, gate, profile, dev, anchor)
        )
        if prior:
            check(
                prior["evidence"] == evidence
                and prior["cursor"] == cursor
                and prior["profile"] == profile
                and prior["score"] == dev
                and prior["gates"]["chain"] == gate
                and prior["canonical"] == anchor,
                "previously accepted evidence changed",
            )
        else:
            check(record == side, "latest metadata changed")
        start = end
        before = hours
    return evidence


def _check_model(run, cfg, metadata, context):
    check(
        run["params"] == PARAMETERS[0]
        and run["trainable"] == PARAMETERS[1]
        and type(run["teacher_params"]) is int
        and run["teacher_params"] > 0
        and all(
            digest(run[k]) == digest(metadata[k])
            for k in (
                "source",
                "config",
                "recipe",
                "release_sha256",
                "seed",
                "world",
                "inventory",
                "long_dev",
                "screen",
                "annotations",
            )
        )
        and run["recipe"] == cfg.fixed()
        and run["config"] == asdict(recipe.preset(cfg.arm))
        and run["source"] == context["source"]
        and run["release_sha256"] == context["release"]
        and run["seed"] == 42
        and run["world"] == 8
        and run["annotations"] is None,
        "state model or release changed",
    )


def inspect(private, pilot, arm, context):
    """Reconcile a complete allocation history and recompute the latest gates."""
    rid = recipe.design(arm)["id"]
    shared = mount.shared(pilot)
    archive = history(private, shared, rid, context, pilot=pilot)
    alias = private / "results" / rid
    out = shared / "results" / rid
    if archive is None:
        check(
            not os.path.lexists(alias) and not os.path.lexists(out), "untracked results"
        )
        return None
    mount.directory(out, True)
    check(alias.is_symlink() and alias.readlink() == out, "different worker storage")
    cursor = mount.read(out / "latest.json", private=True)
    step = cursor["step"]
    state = mount.regular(out / "status").read_text().strip()
    requested = archive["through"]
    check(
        type(step) is int
        and STOPS[0] <= step <= requested
        and (
            state == "complete"
            if step == requested
            else state == "paused at checkpoint"
        )
        and (step == requested or target(step) == requested),
        "incomplete qualification, blocked run or invalid checkpoint",
    )
    cfg = recipe.Recipe(**recipe.design(arm, requested))
    run = audit.metadata(out)
    side = mount.read(out / f"step-{step:06d}.json")
    check(
        run["requested"] == requested
        and cursor
        == dict(file=f"step-{step:06d}.pt", step=step, sha256=side["sha256"]),
        "wrong restore file",
    )
    _check_model(run, cfg, side, context)
    model, payload = checkpoint.load(
        out / cursor["file"],
        pilot,
        arm=arm,
        step=step,
        sha256=cursor["sha256"],
        release_sha256=context["release"],
    )
    del model
    with mount.regular(out / "training.jsonl").open() as fp:
        rows = [json.loads(line) for line in fp]
    check(
        len(rows) == step
        and rows[-1]["hours"] == side["hours"]
        and rows[-1]["tokens"] == payload["positions"],
        "incomplete training receipt",
    )
    check(
        payload["metadata"] == digest({k: v for k, v in side.items() if k != "sha256"})
        and all(row["tokens"] == replay.TOKENS[i] for i, row in enumerate(rows, 1))
        and all(0 < a["hours"] < b["hours"] for a, b in zip(rows, rows[1:])),
        "unbound metadata or discontinuous training clock",
    )
    credit = recipe.schedule.counted_hours(rows)
    check(0 < credit <= side["hours"] <= archive["paid"], "unverified update clock")
    profile = common.profile(out)
    prefixes = {}
    gate = gate_chain(out, step, *archive["origin"], prefixes=prefixes)
    milestone = replay.last_milestone(step)
    dev = mount.read(out / f"dev-{milestone}.json")
    check(
        dev["hours"] == rows[milestone - 1]["hours"]
        and dev["causal"] == rows[milestone - 1]["dev"]
        and math.isfinite(dev["causal"])
        and dev["causal"] > 0,
        "unlinked development result",
    )
    if milestone <= config.ENDS[0]:
        check(layout.cases(dev) == layout.CASES, "wrong student panel")
        layout.summary(dev)
    else:
        common.long_eval._checked(dev, config.STEPS[milestone - 1][1])
    canonical = None
    if step >= config.ENDS[0]:
        canonical = digest(mount.read(out / "canonical-8834.json"))
    evidence = validate_prefixes(
        out, archive, rows, side, prefixes, canonical, digest(profile), credit
    )
    check(
        mount.read(out / "latest.json", private=True) == cursor
        and mount.read(out / f"step-{step:06d}.json") == side
        and archive == history(private, shared, rid, context, pilot=pilot),
        "changed review inputs",
    )
    return dict(
        arm=arm,
        id=rid,
        step=step,
        status=state,
        context=digest(context),
        attempts=archive["attempts"],
        archive=archive["archive"],
        cursor=digest(cursor),
        score=digest(dev),
        profile=digest(profile),
        canonical=canonical,
        gates=gate,
        evidence=evidence,
        positions=payload["positions"],
        update_hours=credit,
        scheduler_hours=archive["paid"],
        passed=(state == "complete"),
    )


def prepare(private, pilot, commit, arm, stop, minutes):
    """Form one ticket in memory. It is never published, signed or dispatched here."""
    check(
        is_hash(commit) and ops.git("rev-parse", "HEAD") == commit,
        "wrong release commit",
    )
    for path in (private, pilot):
        check(
            path.is_absolute() and not path.is_relative_to(ops.REPO),
            "private paths required",
        )
    mount.directory(private, True)
    mount.active(private, pilot)
    check(not os.path.lexists(mount.shared(pilot) / "pause"), "worker paused")
    cfg = recipe.design(arm, stop)
    spec = recipe.spec_for(cfg, minutes)
    recipe.schedule.check_calendar(minutes)
    prior = cost_context(private)
    code = private / "release" / commit
    release = sha(mount.regular(code / "files.sha256"))
    mount.inventory(code, release)
    check(
        mount.TEACHER == TEACHER
        and ops.check_inputs(private, pilot, spec) == {TEACHER: TEACHER_DIGEST},
        "different teacher",
    )
    mount.teacher((private / TEACHER).parent, TEACHER_DIGEST, mounted=False)
    check(
        layout.commitment(pilot) == layout.CASES
        and layout.commitment(pilot, False) == layout.SUFFIXES,
        "changed development panel",
    )
    context = dict(
        commit=commit,
        release=release,
        source=recipe.identity("research"),
        prior=digest(prior),
        billing=ledger.PROJECT,
        teacher=TEACHER_DIGEST,
        teacher_sidecar=mount.SIDECAR,
    )
    evidence = inspect(private, pilot, arm, context)
    proposal = plan(arm, stop, minutes, context, evidence)
    train.preflight(recipe.Recipe(**cfg), private / "results", proposal["ticket"])
    return proposal
