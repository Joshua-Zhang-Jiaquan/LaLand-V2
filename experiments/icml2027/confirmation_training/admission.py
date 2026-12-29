"""Offline, independently pinned single-segment permits and restart reconstruction."""

from hashlib import sha256

from data import check, read, sha
from finalist_dev.records import _json
from long_training import contract as c, evidence as ev
from phase_d_parent import replay
from staged_training import contract as ct, evidence as proof
from training import config

from . import gates, runtime
from .registration import VERSION


def prefix_receipts(home, pins):
    """Later writes may extend a ledger. Earlier approved bytes must remain unchanged."""
    history, costs = sha256(), sha256()
    with (home / "training.jsonl").open("rb") as fp:
        for i in range(1, max(pins) + 1):
            line = fp.readline()
            check(line.endswith(b"\n"), "truncated prior history")
            history.update(line)
            if i in pins:
                check(history.hexdigest() == pins[i]["training"], "changed history prefix")
    remaining = set(pins)
    with (home / "cost.jsonl").open("rb") as fp:
        for line in fp:
            costs.update(line)
            if b'"exit"' in line:
                event = _json(line)
                step = event["step"]
                if step in pins and event["event"] == "exit":
                    check(costs.hexdigest() == pins[step]["cost"], "changed charge prefix")
                    remaining.remove(step)
                    if not remaining:
                        return
    raise ValueError("missing prior exit")


def validate_grants(paths, run, state):
    """Authenticate every prior permit against the embedded append-only checkpoint map."""
    previous, prefixes = {}, {}
    end = 0
    for raw in sorted(state["grants"], key=int):
        first, pin = int(raw), state["grants"][raw]
        check(
            raw == str(first) and 1 <= first <= state["step"] and first <= end + 1,
            "missing or invalid grant interval",
        )
        stage = config.STEPS[first - 1][0]
        home = paths.home(stage)
        grant = c.checked_plan(home / f"grant-{first:06d}.json", pin)
        check(
            grant["protocol"] == VERSION
            and grant["run_sha256"] == c.digest(run.binding)
            and grant["approved"] == run.binding["approved"]
            and grant["run_id"] == run.name
            and grant["start"] == first
            and gates.Stage(grant["width"]).index == stage
            and grant["prior_grants_sha256"] == c.digest(previous),
            "changed prior grant",
        )
        gates.Stage(grant["width"]).require_stop(grant["until"], grant["qualification_sha256"])
        if first > 1:
            folder = paths.home(config.STEPS[first - 2][0])
            meta = read(folder / f"step-{first-1:06d}.json")
            run.check_meta(meta)
            prefixes.setdefault(folder, {})[first - 1] = grant["prefix"]
            check(
                meta["grants"] == previous
                and meta["sha256"] == grant["checkpoint_sha256"]
                and sha(folder / f"step-{first-1:06d}.json") == grant["prefix"]["sidecar"],
                "changed handoff checkpoint",
            )
        previous[raw] = pin
        end = grant["until"]
    check(previous and state["step"] <= end, "unapproved checkpoint")
    for home, pins in prefixes.items():
        prefix_receipts(home, pins)
    return grant


def timeline(out, run, meta, grant):
    step = meta["step"]
    ev.timeline(out, step, run.recipe)
    with (out / "training.jsonl").open("rb") as fp:
        for i, expected in enumerate(runtime.history(run.schedule, step), 1):
            row = _json(fp.readline())
            check(
                row["input_sha256"] == expected
                and row["packed"] == (run.recipe.policy if i < c.BASE else None)
                and 0 < row["peak_board_fraction"] < ev.LIMIT,
                "training order or profile changed",
            )
        check(
            not fp.read()
            and row["hours"] == meta["hours"]
            and row["input_sha256"] == meta["input_sha256"],
            "uncommitted or inconsistent ledger",
        )
    previous = 0.0
    last = None
    with (out / "cost.jsonl").open("rb") as fp:
        for raw in fp:
            row = _json(raw)
            check(
                raw.endswith(b"\n")
                and ev.finite(row["hours"])
                and row["hours"] >= previous
                and row["step"] <= step,
                "changed trainer clock",
            )
            previous = row["hours"]
            last = row
    check(
        last
        and last["event"] == "exit"
        and last["step"] == step
        and previous >= meta["hours"]
        and last["grant_sha256"] == c.digest(grant),
        "unclean or differently approved exit",
    )
    return previous


def prior(paths, run, folder, checkpoint):
    """Require one durable, fully restored boundary or a clean operator pause."""
    cursor = read(folder / "latest.json")
    step = cursor["step"]
    check(
        type(step) is int
        and 1 <= step <= len(config.STEPS)
        and folder == paths.home(config.STEPS[step - 1][0])
        and cursor == dict(file=f"step-{step:06d}.pt", step=step, sha256=checkpoint),
        "unapproved cursor",
    )
    state = ct.cursor(folder, step, checkpoint)
    run.check_meta(state)
    ct.frontier(state, run.releases, step)
    grant = validate_grants(paths, run, state)
    binding = read(folder / "run.json")
    run.check_meta(binding)
    check(
        binding["grant_sha256"] == c.digest(grant)
        and binding["params"] == run.model["parameters"]
        and (binding["teacher_params"] > 0) == bool(run.recipe.teacher_sha256),
        "run receipt mismatch",
    )
    billed = timeline(folder, run, state, grant)
    if step <= c.BASE:
        replay.parent(run.registration.lock, run.releases, run.name, folder, checkpoint)
    else:
        ct.verify_optimizer(folder, run.recipe, step)
    return state, grant, billed


def parent(paths, stage):
    out = paths.home(stage.index)
    if (out / "latest.json").exists() or not stage.index:
        return out
    return paths.home(stage.index - 1)


def stage_plan(paths, run, stage, clearance, policy):
    """Validate all prior gates and recover the exact execution policy."""
    if stage.index == 0:
        check(clearance is None and policy is None, "unexpected initial clearance")
        return gates.parent_plan(run), None
    if stage.index == 1:
        receipt = gates.prior_boundary(paths, run, 0, gates.parent_plan(run), clearance)
        policy = {"mode": "stream"} if policy is None else policy
        return c.parent_plan(paths.parent16, receipt["checkpoint_sha256"], policy), None
    check(policy is None and c.is_hash(clearance), "clearance required or unexpected policy")
    if stage.index == 2:
        checkpoint = read(paths.parent65 / "latest.json")["sha256"]
        preflight = clearance
    else:
        origin = proof.operator_plan(paths.out / "plan-131072.json")["origin"]
        checkpoint = origin["checkpoint_sha256"]
        preflight = origin["preflight_sha256"]
    chain = gates.chain_for(paths, run, stage, checkpoint, preflight)
    check(chain.clearance == clearance, "unapproved stage handoff")
    return chain.plan(stage), chain


def pack(
    paths, run, width, until, *, checkpoint=None, clearance=None, qualification=None, policy=None
):
    """Construct one candidate permit from the externally pinned registration and cursor."""
    paths.protect()
    stage = gates.Stage(width)
    stage.require_stop(until, qualification)
    out = paths.home(stage.index)
    home = parent(paths, stage)
    fresh = not (home / "latest.json").exists()
    if not (out / "latest.json").exists() and out.exists():
        check(all(p.name == ".trainer.lock" for p in out.iterdir()), "untracked output")
    if fresh:
        check(
            stage.index == 0 and checkpoint is None and qualification is None,
            "start at 16K from scratch",
        )
        step, previous, prefix = 0, {}, None
    else:
        state, last_grant, _ = prior(paths, run, home, checkpoint)
        step, previous = state["step"], state["grants"]
        check(
            stage.first - 1 <= step < until
            and not state.get("blocked")
            and (
                state.get("pending") == "separate 131072 check"
                if step == c.LAST
                else not state.get("pending")
            )
            and (step >= stage.profile if qualification else step < stage.profile),
            "wrong stage cursor or held gate",
        )
        if step >= stage.first:
            check(last_grant["clearance_sha256"] == clearance, "changed clearance")
            if step > stage.profile:
                check(
                    last_grant["qualification_sha256"] == qualification, "changed qualification"
                )
        prefix = dict(
            sidecar=sha(home / f"step-{step:06d}.json"),
            training=sha(home / "training.jsonl"),
            cost=sha(home / "cost.jsonl"),
            status=sha(home / "status"),
        )
    plan, chain = stage_plan(paths, run, stage, clearance, policy)
    if not fresh and step >= stage.first:
        check(last_grant["plan"] == plan, "different worker plan")
    if qualification:
        gates.profile(paths, run, stage, plan, qualification)
    grant = dict(
        protocol=VERSION,
        run_id=run.name,
        approved=run.binding["approved"],
        run_sha256=c.digest(run.binding),
        release_sha256=run.release,
        width=width,
        start=step + 1,
        until=until,
        plan=plan,
        prefix=prefix,
        prior_grants_sha256=c.digest(previous),
        checkpoint_sha256=checkpoint,
        qualification_sha256=qualification,
        clearance_sha256=clearance,
    )
    return grant, chain


def verify(paths, run, grant, pin):
    check(c.is_hash(pin) and c.digest(grant) == pin, "unapproved permit")
    actual, chain = pack(
        paths,
        run,
        grant["width"],
        grant["until"],
        checkpoint=grant["checkpoint_sha256"],
        clearance=grant["clearance_sha256"],
        qualification=grant["qualification_sha256"],
        policy=grant["plan"].get("policy") if grant["width"] == 65536 else None,
    )
    check(c.digest(actual) == pin, "permit inputs or recovery prefix changed")
    return chain
