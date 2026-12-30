"""Read-only recovery of development histories and gate approvals from frozen artifacts."""

from confirmation import stages
from confirmation_training import admission, gates
from data import check, sha
from evaluation import decision
from long_training import contract as c
from staged_training import evidence as proof


def _approvals(paths, run, meta, plan):
    """Bind every resumed segment to the same plan, parent clearance and profile."""
    anchors = plan["paired"]["boundaries"]
    continuation = proof.operator_plan(paths.parent65 / "continuation.json")
    long_plan, _ = admission.stage_plan(
        paths, run, gates.Stage(65536), anchors["16384"], continuation["policy"]
    )
    check(c.digest(long_plan) == c.digest(continuation), "changed 65K plan")
    gates.prior_boundary(paths, run, 1, long_plan, anchors["65536"])
    plans = [gates.parent_plan(run), long_plan]
    plans.extend(proof.operator_plan(paths.out / f"plan-{w}.json") for w in stages.CAPS[2:])
    clearance = [None, anchors["16384"], plan["origin"]["preflight_sha256"]]
    clearance.extend(sha(paths.out / f"boundary-{w}.json") for w in stages.CAPS[2:-1])
    approvals = [sha(paths.home(i) / f"qualification-{w}.json") for i, w in enumerate(stages.CAPS)]
    starts = {int(k) for k in meta["grants"]}
    for width in stages.CAPS:
        stage = gates.Stage(width)
        check({stage.first, stage.profile + 1} <= starts, "missing profile or continuation")
    for key, pin in meta["grants"].items():
        step = int(key)
        i = decision.STEPS[step - 1][0]
        stage = gates.Stage(stages.CAPS[i])
        grant = c.checked_plan(paths.home(i) / f"grant-{step:06d}.json", pin)
        after = step > stage.profile
        check(
            grant["release_sha256"] == run.release
            and grant["clearance_sha256"] == clearance[i]
            and grant["qualification_sha256"] == (approvals[i] if after else None)
            and grant["until"] == (stage.last if after else stage.profile)
            and c.digest(grant["plan"]) == c.digest(plans[i]),
            "changed execution or approval across permits",
        )


def terminal(paths, run, permit, pins, checkpoint):
    """Rebuild the terminal inspection, retaining its full History packet only in memory."""
    final = gates.Stage(stages.CAPS[-1])
    check(
        c.digest(permit) == pins["permit"]
        and permit["width"] == final.width
        and permit["until"] == final.last
        and permit["run_id"] == run.name
        and permit["run_sha256"] == c.digest(run.binding)
        and c.is_hash(permit["qualification_sha256"]),
        "expected the registered terminal permit",
    )
    meta, actual, billed = admission.prior(paths, run, paths.out, checkpoint)
    check(
        c.digest(actual) == pins["permit"] == meta["grants"][str(permit["start"])]
        and meta["step"] == final.last
        and meta["tokens"] == 10**10
        and not meta.get("blocked")
        and not meta.get("pending")
        and (paths.out / "status").read_text().strip() == "10B complete, awaiting review",
        "unconfirmed terminal exit",
    )
    plan, chain = admission.stage_plan(paths, run, final, permit["clearance_sha256"], None)
    check(c.digest(plan) == c.digest(permit["plan"]), "changed terminal plan")
    _approvals(paths, run, meta, plan)
    approval = permit["qualification_sha256"]
    gates.profile(paths, run, final, plan, approval)
    receipt = gates.boundary(paths, run, final, plan, approval, chain)
    proof.check_receipt(paths.out / f"boundary-{final.width}.json", pins["boundary"], receipt)
    packet = chain.packet()
    check(
        receipt["passed"] is receipt["complete"] is True
        and receipt["checkpoint_sha256"] == checkpoint
        and receipt["packet_sha256"] == c.digest(packet)
        and receipt["ledger"]["checkpoint_hours"] == meta["hours"] <= billed,
        "incomplete or altered stage history",
    )
    return packet, meta["hours"], billed
