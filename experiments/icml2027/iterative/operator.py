"""One reviewed development operation, under the shared lease and billing ledger."""

import fcntl
import shlex
from types import SimpleNamespace

from campaign.matrix import TEACHER
from confirmation_training.binding import bind
from dispatch_guard import admission
from evaluation.long_context import digest, is_hash
from ops import controller as ops
from phase_c_handoff.operator import capacity
from .campaign import VERSION, Recipe, check_calendar, require
from .train import preflight
from .worker import module


def spec_for(config, minutes):
    recipe = Recipe(**config)
    require(type(minutes) is int and 15 <= minutes <= 210, "development reservation")
    spec = dict(
        id=recipe.id,
        config=config,
        kind="train",
        minutes=minutes,
        phase="finalist" if recipe.steps == 2048 else "screen",
    )
    if recipe.teacher_sha256:
        spec["teacher"] = TEACHER
    ops.validate_spec(spec)
    return spec


def inventory(private, spec):
    """Count all prior versions of this cycle's choices, including failed attempts."""
    recipe = Recipe(**spec["config"])
    ids = set()
    for path in (private / "ledger").glob(VERSION + "-*/*/spec.json"):
        prior = ops.read(path)
        if prior["phase"] == "finalist" and prior["config"]["cycle"] == recipe.cycle:
            ids.add(prior["id"])
    if spec["phase"] == "finalist":
        ids.add(recipe.id)
    require(len(ids) <= 4, "four extensions per cycle")


def command(args):
    shell, script, *rest = args
    require(shell == "bash" and script.endswith("/ops/worker.sh"), "wrong entry point")
    return shlex.join([shell, script.removesuffix("ops/worker.sh") + "iterative/worker.sh", *rest])


def execute(private, pilot, review_pin, config, minutes, *, dispatch=False):
    """No job submission unless dispatch is explicitly enabled for this reviewed operation."""
    require(is_hash(review_pin) and type(dispatch) is bool, "review pin")
    require(
        all(
            x.resolve() == x and x.is_dir() and not x.is_relative_to(ops.REPO)
            for x in (private, pilot)
        ),
        "private storage required",
    )
    spec = spec_for(config, minutes)
    recipe = Recipe(**config)
    with (private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = private / "locks" / VERSION / (review_pin + ".json")
        review = ops.read(path)
        require(
            digest(review) == review_pin
            and review["recipes"][recipe.id] == digest(config)
            and review["minutes"][recipe.id] == minutes,
            "operation differs from review",
        )
        commit = review["commit"]
        require(is_hash(commit) and ops.git("rev-parse", "HEAD") == commit, "different release")
        release = private / "release" / commit
        require(
            release.resolve() == release
            and ops.digest(release / "files.sha256") == review["release"],
            "unreviewed training snapshot",
        )
        inventory(private, spec)
        preflight(recipe, private / "results", review)
        base = private / "ledger" / recipe.id
        attempts = sorted(base.glob("*/request.json"))
        attempt = f"{len(attempts)+1:03d}"
        require(
            review["attempts"][recipe.id] == attempt and not (base / attempt).exists(),
            "wrong attempt",
        )
        if attempts:
            out = private / "results" / recipe.id
            cursor = ops.read(out / "latest.json")
            require(
                digest(cursor) == review["cursors"][recipe.id] and cursor["step"] < recipe.steps,
                "unreviewed restart",
            )
        else:
            require(recipe.steps == 120, "qualification first")
        template = ops.read(pilot / "request-003.json")
        parent = ops.q(
            "GetJob", dict(job_id=ops.read(pilot / "receipt-003.json")["Result"]["job_id"])
        )
        ops.validate_template(template, parent)

        def eligible(snapshot, request):
            ops.eligible(snapshot, request)
            require(request == spec and digest(ops.read(path)) == review_pin, "review changed")
            check_calendar(minutes)

        def write(target, value, *args):
            if target.name == "manifest.json":
                require(value["release"] == review["release"], "different release manifest")
                value = dict(value, iterative_review=review_pin)
            ops.save(target, value, True)

        with admission.installed(private, persist=dispatch):
            initial = capacity(private, template, pilot)
            eligible(initial, spec)
            if not dispatch:
                return dict(spec=spec, snapshot=initial, dispatched=False)
            submit = bind(
                ops.submit,
                phase_inventory=inventory,
                train_module=module,
                account=capacity,
                eligible=eligible,
                save=write,
                shlex=SimpleNamespace(join=command),
            )
            return submit(private, pilot, template, spec, commit, bool(attempts))
