"""Reuse measured stage gates, with physical pair identity throughout the review."""

from data import check, read, sha
from confirmation import stages
from finalist_dev.reports import variant
from long_dev131.contract import checked_native
from long_training import contract as c, evidence as ev
from staged_training import contract as ct, evidence as proof
from training import config

from .registration import order


class Stage(ct.Stage):
    def __post_init__(self):
        check(type(self.width) is int and self.width in stages.CAPS, "invalid training width")


def layout(root, run):
    paths = ct.Layout(
        *(root / name / run.name for name in ("parent16", "parent65", "preflight", "staged"))
    )
    paths.protect()
    return paths


class History(proof.Chain):
    """The frozen chain supplies every metric. Bind its review to the registered arm."""

    def plan(self, stage):
        # Preserve the two distinct parent approvals independently of the
        # native 131K observer, which predates confirmation permits.
        return dict(super().plan(stage), paired=self.paired)

    def packet(self):
        return dict(
            protocol=stages.PROTOCOL,
            seed=self.recipe.seed,
            run_id=self.recipe.id,
            source=self.origin["source"],
            variant=variant(self.recipe.fixed()),
            tokenizer=stages.TOKENIZER,
            schedule=self.schedule,
            inventory=config.INVENTORY,
            order=order(self.recipe.seed),
            step128=self.reports[0],
            stages=self.rows,
        )

    def review(self):
        packet = self.packet()
        pin = c.digest(packet)
        return stages.review(packet, expected_sha256=pin), pin


def chain_for(paths, run, stage, checkpoint65, preflight):
    """Rebuild the 65K prefix and each required predecessor, including their approvals."""
    meta = read(paths.parent65 / f"step-{c.LAST:06d}.json")
    run.check_meta(meta)
    check(meta["sha256"] == checkpoint65, "changed 65K handoff")
    chain = History(paths, checkpoint65, preflight, run.release)
    anchors = {}
    for index, width in enumerate(stages.CAPS[:2]):
        out = paths.home(index)
        path = out / f"boundary-{width}.json"
        pin = sha(path)
        receipt = c.checked_plan(path, pin)
        checkpoint = read(out / f"step-{config.ENDS[index]:06d}.json")
        run.check_meta(checkpoint)
        names = [
            f"step-{config.ENDS[index]:06d}.json",
            f"dev-{config.ENDS[index]}.json",
            f"qualification-{width}.json",
        ]
        check(
            receipt["run_sha256"] == c.digest(run.binding)
            and receipt["passed"] is True
            and receipt["width"] == width
            and receipt["step"] == config.ENDS[index]
            and receipt["checkpoint_sha256"]
            == checkpoint["sha256"]
            == chain.rows[index]["checkpoint"]
            and receipt["qualification_sha256"] == sha(out / names[-1])
            and receipt["files"] == proof.documents(out, names),
            "changed parent clearance",
        )
        anchors[str(width)] = pin
    chain.paired = dict(
        run_sha256=c.digest(run.binding),
        order=run.binding["schedule"]["order"],
        boundaries=anchors,
    )
    chain.through(stage)
    check(
        chain.recipe.fixed() == run.recipe.fixed()
        and chain.origin["source"] == run.model["source"]
        and chain.origin["parent_release_sha256"] == run.release,
        "wrong registered prefix",
    )
    return chain


def parent_profile(out, run):
    stage = Stage(16384)
    step = stage.profile
    name = f"step-{step:06d}.json"
    checkpoint = read(out / name)["sha256"]
    state = ct.cursor(out, step, checkpoint)
    run.check_meta(state)
    measured = ev.verify_profile(out, state, run.recipe, 0)
    report = read(out / f"dev-{step}.json")
    checked_native(run.recipe, {k: v for k, v in report.items() if k != "hours"}, stage.width)
    timed = proof.timed_rows(out, 0)
    check(
        report["hours"] == state["hours"] and report["causal"] == timed[-1]["dev"],
        "wrong 16K qualification measurement",
    )
    names = (
        [f"step-{k:06d}.json" for k in stage.pins[:-1]]
        + [f"dev-{step}.json"]
        + [f"{stem}-16384.json" for stem in ("profile", "execution", "cost-profile", "replay")]
    )
    return dict(
        kind="profile",
        step=step,
        width=stage.width,
        run_sha256=c.digest(run.binding),
        checkpoint_sha256=checkpoint,
        files=proof.documents(out, names),
        profile=measured,
        rows_sha256=c.digest(timed),
        requires_external_review=True,
    )


def profile(paths, run, stage, plan, approval=None, *, publish=False):
    out = paths.home(stage.index)
    path = out / f"qualification-{stage.width}.json"
    for step in stage.pins[:-1]:
        run.check_meta(read(out / f"step-{step:06d}.json"))
    if stage.index == 0:
        report = parent_profile(out, run)
    elif stage.index == 1:
        from long_training.worker import receipt

        if publish:
            return receipt(out, run.recipe, plan)
        ev.verify_approval(out, run.recipe, plan, approval)
        return approval
    else:
        report = proof.profile(out, run.recipe, plan)
    if publish:
        return ct.publish_once(path, report)
    proof.check_receipt(path, approval, report)
    return approval


def boundary(paths, run, stage, plan, approval, chain=None):
    if stage.index >= 2:
        return chain.boundary(stage, approval)
    profile(paths, run, stage, plan, approval)
    step, out = stage.last, paths.home(stage.index)
    name = f"step-{step:06d}.json"
    checkpoint = read(out / name)["sha256"]
    state = ct.cursor(out, step, checkpoint)
    run.check_meta(state)
    dev = read(out / f"dev-{step}.json")
    if not stage.index:
        refs = (read(out / "dev-128.json"),)
        for raw in (dev, *refs):
            checked_native(
                run.recipe,
                {k: v for k, v in raw.items() if k not in ("promotion", "hours")},
                16384,
            )
    else:
        refs = ev.references(paths.parent16, run.recipe)
        checked_native(run.recipe, dev, stage.width, boundary=True)
    passed = stages._gate(dev, stage.width, refs)["passed"]
    check(
        (not state.get("blocked") if passed else state.get("blocked") == step)
        and dev["hours"] == state["hours"]
        and dev["promotion"] is (passed and not stage.index)
        and (
            not stage.index
            or (
                dev["gate_65536"] is passed
                and dev["requires_131072"] is passed
                and state.get("pending") == ("separate 131072 check" if passed else None)
                and state["qualification_sha256"] == approval
            )
        ),
        "changed boundary or promotion",
    )
    return dict(
        kind="boundary",
        width=stage.width,
        step=step,
        positions=c.TOKENS[step],
        checkpoint_sha256=checkpoint,
        run_sha256=c.digest(run.binding),
        qualification_sha256=approval,
        plan_sha256=c.digest(plan),
        files=proof.documents(
            out, [name, f"dev-{step}.json", f"qualification-{stage.width}.json"]
        ),
        passed=passed,
        requires_preflight=bool(stage.index and passed),
        requires_external_review=True,
    )


def parent_plan(run):
    return dict(width=16384, policy=run.recipe.policy, run_sha256=c.digest(run.binding))


def prior_boundary(paths, run, index, plan, expected):
    out = paths.home(index)
    stage = Stage(stages.CAPS[index])
    path = out / f"boundary-{stage.width}.json"
    receipt = c.checked_plan(path, expected)
    check(
        receipt["passed"] is True
        and receipt == boundary(paths, run, stage, plan, receipt["qualification_sha256"]),
        "unverified earlier boundary",
    )
    return receipt
