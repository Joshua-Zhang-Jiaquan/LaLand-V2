"""Replay training-boundary evidence without reading a corpus or advancing a model."""

import hashlib
import json

from data import check, read, sha
from confirmation import stages
from long_training import contract as c, evidence as ev
from long_dev131.contract import checked_native
from training import config, execution, qualification

from . import contract as ct


def cost_lines(out, inherited):
    path = out / "cost.jsonl"
    if path.exists():
        previous = inherited
        with path.open("rb") as fp:
            for raw in fp:
                event = json.loads(raw)
                check(
                    raw.endswith(b"\n")
                    and ev.finite(event["hours"])
                    and event["hours"] >= previous
                    and type(event["step"]) is int
                    and c.LAST <= event["step"] <= config.ENDS[-1],
                    "invalid charged clock",
                )
                previous = event["hours"]
                yield raw, event


def charged(out, origin, step):
    """Keep abandoned attempts. Only a published checkpoint fixes the update cursor."""
    previous = origin["inherited_gpu_hours"]
    for _, event in cost_lines(out, previous):
        if event["event"] in ("restored", "checkpoint"):
            check(event["step"] <= step, "cursor behind a committed checkpoint")
        previous = event["hours"]
    return accounting(origin, previous)


def ledger(out, step, checkpoint, inherited):
    """Commit prefixes through the first successful restore of this exact checkpoint."""
    h = hashlib.sha256()
    with (out / "training.jsonl").open("rb") as f:
        for _ in range(step):
            line = f.readline()
            check(line.endswith(b"\n"), "truncated history")
            h.update(line)
    row = json.loads(line)
    cost = hashlib.sha256()
    for line, event in cost_lines(out, inherited):
        cost.update(line)
        previous = event["hours"]
        if (
            event["step"] == step
            and event["event"] == "restored"
            and event.get("checkpoint_sha256") == checkpoint
        ):
            check(previous >= row["hours"] >= inherited, "inherited clock lost")
            return dict(
                training_sha256=h.hexdigest(),
                cost_sha256=cost.hexdigest(),
                trainer_gpu_hours=previous,
                checkpoint_hours=row["hours"],
                development=row.get("dev"),
            )
    raise ValueError("missing durable restore evidence")


def accounting(origin, trainer_hours):
    preflight = origin["preflight_gpu_hours"]
    check(ev.finite(trainer_hours) and trainer_hours >= origin["inherited_gpu_hours"], "clock")
    return dict(
        trainer_gpu_hours=trainer_hours,
        inherited_trainer_gpu_hours=origin["inherited_gpu_hours"],
        separate_preflight_gpu_hours=preflight,
        combined_gpu_hours=trainer_hours + preflight,
    )


def replay_check(record, work, cfg, plan):
    """The frozen verifier has a 65K default for dense attention. Supply the true width."""
    s = ct.Stage(plan["width"])
    dense = cfg.get("family") == "dense"
    ev.verify_replay(record, work, {} if dense else cfg, s.index, plan)
    if dense:
        ev.dense_counts(work["operators"], cfg, plan["execution"]["segment"], width=s.width)


def replay_files(out, state, plan):
    s = ct.Stage(plan["width"])
    record = read(out / f"replay-{s.width}.json")
    path = out / f"execution-{s.width}.json"
    check(
        record == state["replays"][str(s.index)] and record["execution_sha256"] == sha(path),
        "replay files changed",
    )
    work = read(path)
    replay_check(record, work, state["config"], plan)
    return work


def timed_rows(out, stage):
    start = config.STARTS[stage]
    with (out / "training.jsonl").open() as f:
        return [json.loads(line) for i, line in enumerate(f, 1) if start <= i < start + 120]


def documents(out, names):
    check(
        all((out / n).is_file() and not (out / n).is_symlink() for n in names),
        "missing frozen evidence",
    )
    return {n: sha(out / n) for n in names}


def check_receipt(path, expected, report):
    check(
        c.is_hash(expected)
        and c.digest(report) == expected
        and path.read_bytes() == c.canonical(report),
        "changed or unapproved stage receipt",
    )


def operator_plan(path):
    return c.checked_plan(path, sha(path))


def checkpoint(out, step, plan, approval=None):
    """Recheck stage lineage against the immutable plan and each previous review."""
    s = ct.Stage(plan["width"])
    origin = plan["origin"]
    path = out / f"step-{step:06d}.json"
    digest = read(path)["sha256"]
    state = ct.cursor(out, step, digest)
    expected = dict(
        source=origin["source"],
        release_sha256=origin["release_sha256"],
        qualification_sha256=origin["qualification_sha256"],
        preflight_sha256=origin["preflight_sha256"],
        world=c.WORLD,
        inventory=config.INVENTORY,
        long_dev=config.LONG_DEV,
    )
    approved = dict(plan["prior_approvals"])
    if step > s.profile:
        check(c.is_hash(approval), "missing current review")
        approved[str(s.index)] = approval
    plans = {**plan["prior_plans"], str(s.index): c.digest(plan)}
    ct.validate_state(state, expected, step, state["data"], plans, approved)
    check(
        ct.inheritance(state, s) == plan["inherited_state_sha256"]
        and c.digest(state["long_execution"]) == origin["long_plan_sha256"]
        and c.digest(state["recipe"]) == origin["recipe_sha256"]
        and state["recipe"]["teacher_sha256"] == origin["teacher_sha256"]
        and not state.get("pending")
        and (step == s.last or not state.get("blocked")),
        "wrong recipe or pending review",
    )
    trace = ledger(out, step, digest, origin["inherited_gpu_hours"])
    check(trace["checkpoint_hours"] == state["hours"], "checkpoint clock")
    return state, digest, trace


def profile(out, recipe, plan):
    s = ct.Stage(plan["width"])
    ev.timeline(out, s.profile, recipe)
    meta, digest, trace = checkpoint(out, s.profile, plan)
    for i in (s.first, s.replay):
        row, _, _ = checkpoint(out, i, plan)
        check(
            row["config"] == meta["config"]
            and (i == s.first or row["replays"] == meta["replays"]),
            "replay lineage",
        )
    rows = timed_rows(out, s.index)
    measured = qualification.summarize(rows, s.index)
    work = replay_files(out, meta, plan)
    check(
        measured == read(out / f"profile-{s.width}.json")
        and measured["peak_board_fraction"] < ev.LIMIT
        and measured["trainer_hours"] > 0
        and execution.rates(work, measured) == read(out / f"cost-profile-{s.width}.json"),
        "profile could not be reconstructed",
    )
    dev = read(out / f"dev-{s.profile}.json")
    checked_native(recipe, {k: v for k, v in dev.items() if k != "hours"}, s.width)
    check(dev["hours"] == meta["hours"] and dev["causal"] == rows[-1]["dev"], "profile metric")
    names = (
        [
            f"{kind}-{s.width}.json"
            for kind in ("plan", "profile", "replay", "execution", "cost-profile")
        ]
        + [f"step-{i:06d}.json" for i in s.pins[:-1]]
        + [f"dev-{s.profile}.json"]
    )
    return dict(
        version=ct.VERSION,
        kind="profile",
        plan_sha256=c.digest(plan),
        width=s.width,
        step=s.profile,
        positions=c.TOKENS[s.profile],
        checkpoint_sha256=digest,
        files=documents(out, names),
        ledger=trace,
        profile=measured,
        metrics_sha256=c.digest(rows),
        accounting=accounting(plan["origin"], trace["trainer_gpu_hours"]),
        replay_verified=True,
        requires_external_review=True,
    )


def verify_profile(out, recipe, plan, approval):
    s = ct.Stage(plan["width"])
    report = profile(out, recipe, plan)
    check_receipt(out / f"qualification-{s.width}.json", approval, report)
    return report


class Chain:
    """Rebuild the observed prefix. A fresh invocation can authorize only one width."""

    def __init__(self, paths, checkpoint65, preflight, release):
        self.paths = paths
        self.source = ct.sources()
        self.schedule = ct.schedule_guard()
        self.origin, self.recipe, prefix = ct.origin(paths, checkpoint65, preflight, release)
        self.approvals = {}
        self.plans = {}
        self.checkpoint = checkpoint65
        self.clearance = preflight
        self.rows = prefix["stages"]
        self.reports = [prefix["step128"], *(row["development"] for row in self.rows)]
        check(len(self.rows) == 2 and self.rows[1]["checkpoint"] == checkpoint65, "65K prefix")
        check(not self.review()[0]["stopped"], "prior stage failed")

    def add_row(self, index, digest, extra=None):
        home = self.paths.home(index)
        width = stages.CAPS[index]
        step = config.ENDS[index]
        report = read(home / f"dev-{step}.json")
        checked_native(
            self.recipe,
            {k: v for k, v in report.items() if k not in ("hours", "promotion")},
            width,
        )
        reference = self.rows[1]["check_131072"]
        for record in (report, extra):
            if record is not None:
                check(
                    record["linked"]["bindings"] == reference["linked"]["bindings"]
                    and all(
                        all(a[k] == b[k] for k in ("domain", "id", "suffix", "tokens", "bytes"))
                        for a, b in zip(
                            record["constructed"], reference["constructed"], strict=True
                        )
                    ),
                    "changed linked or constructed targets",
                )
        row = dict(
            width=width,
            step=step,
            positions=c.TOKENS[step],
            checkpoint=digest,
            profile=read(home / f"profile-{width}.json"),
            replay=read(home / f"replay-{width}.json"),
            measurements=timed_rows(home, index),
            execution_sha256=sha(home / f"execution-{width}.json"),
            development=report,
            check_131072=extra,
        )
        self.rows.append(row)
        self.reports.append(report)

    def review(self):
        packet = dict(
            protocol=stages.PROTOCOL,
            seed=self.recipe.seed,
            source=self.origin["source"],
            variant=self.origin["recipe_sha256"],
            tokenizer=stages.TOKENIZER,
            schedule=self.schedule,
            inventory=config.INVENTORY,
            order=c.digest([config.INVENTORY, self.schedule, self.recipe.seed]),
            step128=self.reports[0],
            stages=self.rows,
        )
        digest = c.digest(packet)
        return stages.review(packet, expected_sha256=digest), digest

    def plan(self, stage):
        check(len(self.rows) == stage.index, "stage order")
        prior = read(self.paths.home(stage.index - 1) / f"step-{stage.first-1:06d}.json")
        check(prior["sha256"] == self.checkpoint, "wrong parent sidecar")
        return dict(
            inherited_state_sha256=ct.inheritance(prior, stage),
            version=ct.VERSION,
            sources=self.source,
            schedule=self.schedule,
            width=stage.width,
            first=stage.first,
            profile_stop=stage.profile,
            last=stage.last,
            positions=c.TOKENS[stage.last],
            execution=stage.stream(self.recipe),
            origin=self.origin,
            prior_plans=dict(self.plans),
            prior_approvals=dict(self.approvals),
            checkpoint_sha256=self.checkpoint,
            clearance_sha256=self.clearance,
        )

    def boundary(self, stage, approval):
        """Consume one observed endpoint in memory. Never edit a prior stage."""
        plan = self.plan(stage)
        out = self.paths.out
        check(operator_plan(out / f"plan-{stage.width}.json") == plan, "changed plan")
        verify_profile(out, self.recipe, plan, approval)
        ev.timeline(out, stage.last, self.recipe)
        state, digest, trace = checkpoint(out, stage.last, plan, approval)
        replay_files(out, state, plan)
        extra_path = out / f"gate-131072-{stage.last}.json"
        extra = read(extra_path) if extra_path.exists() else None
        if extra is not None:
            checked_native(self.recipe, extra, 131072)
        self.add_row(stage.index, digest, extra)
        review, packet = self.review()
        row = self.reports[-1]
        passed = review["checked"][-1]["passed"]
        check(
            row["hours"] == state["hours"]
            and row["causal"] == trace["development"]
            and (not state.get("blocked") if passed else state.get("blocked") == stage.last),
            "endpoint state",
        )
        names = [
            f"step-{stage.last:06d}.json",
            f"dev-{stage.last}.json",
            f"qualification-{stage.width}.json",
        ] + ([extra_path.name] if extra else [])
        receipt = dict(
            version=ct.VERSION,
            kind="boundary",
            width=stage.width,
            step=stage.last,
            positions=c.TOKENS[stage.last],
            plan_sha256=c.digest(plan),
            qualification_sha256=approval,
            checkpoint_sha256=digest,
            files=documents(out, names),
            ledger=trace,
            ordered_review=review,
            packet_sha256=packet,
            accounting=accounting(self.origin, trace["trainer_gpu_hours"]),
            passed=passed,
            complete=review["complete"],
            requires_external_review=True,
        )
        self.checkpoint = digest
        self.clearance = c.digest(receipt)
        self.plans[str(stage.index)] = c.digest(plan)
        self.approvals[str(stage.index)] = approval
        return receipt

    def through(self, target):
        for width in ct.WIDTHS:
            if width == target.width:
                break
            path = self.paths.out / f"boundary-{width}.json"
            receipt = self.boundary(ct.Stage(width), read(path)["qualification_sha256"])
            check_receipt(path, self.clearance, receipt)
            check(receipt["passed"], "failed stage cannot advance")
        return self


def rebuild(paths, plan):
    origin = plan["origin"]
    stage = ct.Stage(plan["width"])
    chain = Chain(
        paths, origin["checkpoint_sha256"], origin["preflight_sha256"], origin["release_sha256"]
    ).through(stage)
    check(plan == chain.plan(stage), "approval, source or parent changed")
    return chain


def prepare(paths, width, checkpoint, clearance, release):
    stage = ct.Stage(width)
    if stage.index == 2:
        root, first = checkpoint, clearance
        home = paths.parent65
    else:
        origin = operator_plan(paths.out / "plan-131072.json")["origin"]
        root, first = origin["checkpoint_sha256"], origin["preflight_sha256"]
        home = paths.out
    chain = Chain(paths, root, first, release).through(stage)
    check(
        chain.clearance == clearance
        and chain.checkpoint == checkpoint
        and read(home / "latest.json")
        == dict(step=stage.first - 1, file=f"step-{stage.first - 1:06d}.pt", sha256=checkpoint),
        "explicit matching clearance and committed parent checkpoint required",
    )
    if stage.index > 2:
        charged(home, chain.origin, stage.first - 1)
    ct.verify_optimizer(home, chain.recipe, step=stage.first - 1)
    return chain.plan(stage)
