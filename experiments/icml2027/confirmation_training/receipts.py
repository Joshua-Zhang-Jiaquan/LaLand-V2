"""Offline result detector and physical-pair crossing adapter."""

from data import check, read, sha
from long_training import contract as c
from phase_d_parent import replay
from staged_training import evidence as proof
from training import config

from . import gates, admission


def inspect(paths, run, grant, pin):
    """Fail closed on a changed grant, failed attempt or missing evidence."""
    check(
        c.is_hash(pin)
        and c.digest(grant) == pin
        and grant["run_sha256"] == c.digest(run.binding),
        "wrong operation",
    )
    s = gates.Stage(grant["width"])
    out = paths.home(s.index)
    cursor = read(out / "latest.json")
    meta, original, billed = admission.prior(paths, run, out, cursor["sha256"])
    step = cursor["step"]
    check(
        grant == original
        and grant["start"] <= step <= grant["until"]
        and meta["grants"][str(grant["start"])] == pin
        and read(out / "run.json")["grant_sha256"] == pin,
        "different ending operation",
    )
    plan, chain = admission.stage_plan(
        paths,
        run,
        s,
        grant["clearance_sha256"],
        grant["plan"].get("policy") if s.index == 1 else None,
    )
    check(c.digest(grant["plan"]) == c.digest(plan), "changed plan")
    approval = grant["qualification_sha256"]
    if approval:
        gates.profile(paths, run, s, plan, approval)
    receipt = None
    status = (out / "status").read_text().strip()
    if step < grant["until"]:
        check(not meta.get("blocked") and status == "paused at checkpoint", "not a clean pause")
        label = "paused"
    elif step == s.profile:
        receipt = sha(out / f"qualification-{s.width}.json")
        gates.profile(paths, run, s, plan, receipt)
        check(
            status == ("awaiting profile review" if s.index else "paused at checkpoint"),
            "incorrect qualification state",
        )
        label = "profile"
    else:
        check(step == s.last, "unknown terminal cursor")
        result = gates.boundary(paths, run, s, plan, approval, chain)
        receipt = c.digest(result)
        proof.check_receipt(out / f"boundary-{s.width}.json", receipt, result)
        expected = (
            "complete",
            "awaiting separate 131K review",
            "awaiting next stage clearance",
            "awaiting next stage clearance",
            "10B complete, awaiting review",
        )[s.index]
        if not result["passed"]:
            check(status == "held at development gate", "failed gate status")
            label = "blocked"
        else:
            check(status == expected, "wrong terminal status")
            label = ("passed", "preflight_required", "passed", "passed", "complete")[s.index]
    return dict(
        run_id=run.name,
        width=s.width,
        until=grant["until"],
        step=step,
        status=label,
        checkpoint_sha256=cursor["sha256"],
        receipt_sha256=receipt,
        trainer_gpu_hours=billed,
        review_required=True,
    )


def crossing(registration, root, witness, expected):
    """Check both arm identities and the true order before native cost adjudication."""
    roots = {k: root / k for k in ("parent16", "parent65", "staged")}
    result = replay.crossing(
        registration.lock,
        registration.packet["releases"],
        witness,
        expected=expected,
        roots=roots,
    )
    shared = None
    for row in result["checkpoints"]:
        run = registration.run(row["id"])
        arm = witness["arms"][run.binding["role"]]
        paths = gates.layout(root, run)
        for step in {arm["step"], row["step"]}:
            home = paths.home(config.STEPS[step - 1][0])
            meta = read(home / f"step-{step:06d}.json")
            run.check_meta(meta)
            admission.validate_grants(paths, run, meta)
        pair = run.binding["schedule"]
        check(shared is None or shared == pair, "unmatched pair exposure")
        shared = pair
    return result
