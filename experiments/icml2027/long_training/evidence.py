"""CPU checks for frozen transition receipts and measured eight-rank replay."""

import json
import math

import torch
from data import check, read, sha
from training import execution, qualification, train
from training.config import STARTS, STEPS

from . import contract as c
from .policy import WIDTH

ERRORS = {"objective", "denoise", "answers", "router", "state_loss", "grad"}
LIMIT = 0.968


def finite(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


@torch.no_grad()
def gradients(net):
    vectors = []
    for p in net.parameters():
        if p.requires_grad:
            check(p.grad is not None, "missing clipped derivative")
            stride = max(1, p.numel() // 16)
            vectors.append(p.grad.detach().flatten()[::stride][:16])
    return torch.cat(vectors).float().cpu()


def compare(first, second, first_values, second_values):
    p, g = first_values
    q, h = second_values
    row = qualification.replay_check(first, second, p, q)
    check(
        g.shape == h.shape
        and g.numel() > 0
        and torch.isfinite(g).all().item()
        and torch.allclose(g, h, rtol=0.002, atol=1e-5),
        "clipped derivative mismatch",
    )
    for key in ("width", "batch", "packed", "answer_count", "lr"):
        check(first[key] == second[key], "replay schedule mismatch")
    check(
        math.isclose(first["background"], second["background"], rel_tol=0.002, abs_tol=1e-5),
        "background mismatch",
    )

    def ratio(x, y):
        x, y = x.double(), y.double()
        return float(((x - y).abs() / (1e-5 + 0.002 * y.abs())).max())

    scalar = max(
        abs(first[k] - second[k]) / max(1e-5, 0.002 * abs(first[k]), 0.002 * abs(second[k]))
        for k in ERRORS | {"background"}
    )
    row["tolerance_used"] = max(ratio(p, q), ratio(g, h), scalar)
    check(row["tolerance_used"] <= 1.000001, "replay tolerance")
    check(
        max(first["peak_board_fraction"], second["peak_board_fraction"]) < LIMIT,
        "insufficient replay headroom",
    )
    row.update(
        gradient_values=g.numel(),
        gradient_max_abs=float((g - h).abs().max()),
        peak_board_fraction=max(first["peak_board_fraction"], second["peak_board_fraction"]),
    )
    return row


def dense_counts(ops, cfg, segment, *, width=WIDTH, rows=c.ROWS):
    """Reconstruct every full control layer's right-aligned append arithmetic."""
    check(0 < segment < width and width % segment == 0, "dense append shape")
    # Sum over cuts, including the initial square. All cached prefixes are visible.
    base = rows * cfg["layers"] * cfg["d_model"]
    visible = width * (width + 1) // 2
    rectangle = width * (width + segment) // 2
    for phase, factor in (("forward", 4), ("backward", 10)):
        calls = [
            (k, r)
            for k, r in ops[phase].items()
            if "attention" in k and r.get("fused_attention_rectangle_flops", 0) > 0
        ]
        check(
            sum(r["matrix_flops"] for _, r in calls) == factor * visible * base
            and sum(r["fused_attention_rectangle_flops"] for _, r in calls)
            == factor * rectangle * base
            and sum(r["calls"] for k, r in calls if ".lower_right." in k)
            >= (width // segment - 1) * rows * cfg["layers"],
            "dense tracing or causal arithmetic mismatch",
        )


def verify_replay(replay, work, config, stage=1, plan=None):
    width = STEPS[STARTS[stage] - 1][1]
    check(
        replay["step"] == work["step"] == STARTS[stage] + 1
        and len(replay["checks"]) == c.WORLD
        and work["world"] == c.WORLD
        and work["width"] == width
        and work["batch"] == STEPS[work["step"] - 1][2]
        and work["positions"] == work["batch"] * width
        and c.is_hash(replay["execution_sha256"]),
        "replay dimensions",
    )
    for r in replay["checks"]:
        check(
            r["loss_differences"].keys() == ERRORS
            and type(r["values"]) is int
            and r["values"] > 0
            and all(finite(v) for v in (r["max_abs"], *r["loss_differences"].values())),
            "replay sample",
        )
        if stage:
            check(
                type(r["gradient_values"]) is int
                and r["gradient_values"] > 0
                and finite(r["gradient_max_abs"])
                and finite(r["tolerance_used"])
                and r["tolerance_used"] <= 1.000001
                and 0 < r["peak_board_fraction"] < LIMIT,
                "gradient or memory receipt",
            )
    check(
        [x["rank"] for x in work["workers"]] == list(range(c.WORLD))
        and work["total"]["matrix_flops"] == sum(x["matrix_flops"] for x in work["workers"]) > 0,
        "worker accounting",
    )
    counts = execution.reduce_ops([dict(ops=work["operators"])])
    check(all(counts[k] == work[k] for k in ("total", "phases")), "operator totals")
    if stage:
        check(
            replay["plan_sha256"] == c.digest(plan)
            and len({(r["values"], r["gradient_values"]) for r in replay["checks"]}) == 1,
            "wrong replay policy or partial samples",
        )
        if config.get("family") == "dense":
            dense_counts(work["operators"], config, plan["execution"]["segment"])
        elif config.get("retrieval", "none") != "none" and config["correction"] in (
            "subtract",
            "surviving",
        ):
            for record in work["workers"]:
                mass = record["mass_audit"]
                check(
                    mass["coordinates"] > 0
                    and mass["eps_multiple"] == 16
                    and mass["flagged"] == mass["nonpositive"] == mass["nonfinite"] == 0,
                    "unsafe corrected memory",
                )


def read_replay(out, meta, stage):
    width = STEPS[STARTS[stage] - 1][1]
    replay = read(out / f"replay-{width}.json")
    path = out / f"execution-{width}.json"
    check(
        replay == meta["replays"][str(stage)] and sha(path) == replay["execution_sha256"],
        "replay or counter file changed",
    )
    work = read(path)
    verify_replay(replay, work, meta["config"], stage, meta.get("long_execution"))
    return work


def timeline(out, step, recipe):
    """Validate the data cursor including the short alignment batch. Return only metrics."""
    rows = []
    with (out / "training.jsonl").open() as fp:
        last = 0
        for i in range(1, step + 1):
            line = fp.readline()
            check(line.endswith("\n"), "uncommitted row")
            row = json.loads(line)
            stage, width, batch = STEPS[i - 1]
            check(
                (row["step"], row["stage"], row["width"], row["batch"], row["tokens"])
                == (i, stage, width, batch, c.TOKENS[i])
                and row["lr"] == recipe.lr(i, c.TOKENS[i])
                and row["hours"] >= last
                and math.isfinite(row["hours"])
                and all(finite(row[k]) for k in ERRORS),
                "inconsistent training history",
            )
            if i >= c.FIRST:
                check(
                    row["packed"] is None
                    and 0 < row["peak_board_fraction"] < LIMIT
                    and 0 < row["seconds"]
                    and math.isclose(row["throughput"] * row["seconds"], width * batch),
                    "long update safety",
                )
            last = row["hours"]
            if i <= 120 or c.FIRST <= i <= c.PROFILE:
                rows.append(row)
    return rows


def verify_profile(out, meta, recipe, stage):
    rows = timeline(out, meta["step"], recipe)
    timed = rows[:120] if stage == 0 else rows[120:240]
    measured = qualification.summarize(timed, stage)
    width = measured["width"]
    work = read_replay(out, meta, stage)
    check(
        measured == read(out / f"profile-{width}.json")
        and execution.rates(work, measured) == read(out / f"cost-profile-{width}.json")
        and measured["peak_board_fraction"] < LIMIT
        and measured["trainer_hours"] > 0,
        "unqualified stage profile",
    )
    return measured


def verify_development(recipe, report, span):
    api = train.development_api(recipe)[0]
    check(
        report["span"] == span
        and report["retrieve"] is True
        and report["world"] == c.WORLD
        and report["decoder"]
        == (
            "ar"
            if recipe.model == "controls"
            else recipe.architecture.get("decoder", "diffusion")
        )
        and report.get("family") == recipe.architecture.get("family"),
        "development identity",
    )
    actual = api.aggregate([dict(report, rank=0, world=1)])
    check(
        all(
            actual[k] == report[k]
            for k in (
                "metrics",
                "domains",
                "rows",
                "trials",
                "constructed",
                "causal",
                "denoise",
                "first",
            )
        ),
        "development reconstruction",
    )
    return api


def references(parent, recipe):
    start, finish = (read(parent / f"dev-{step}.json") for step in (128, c.BASE))
    verify_development(recipe, start, 16384)
    api = verify_development(recipe, finish, 16384)
    check(finish["promotion"] is True and api.gate(finish, start), "failed 16K gate")
    return (start, finish)


def parent_evidence(parent, recipe):
    meta = read(parent / "step-008834.json")
    verify_profile(parent, meta, recipe, 0)
    refs = references(parent, recipe)
    costs = [json.loads(line) for line in (parent / "cost.jsonl").read_text().splitlines()]
    check(
        costs
        and all(finite(r["hours"]) for r in costs)
        and max(r["step"] for r in costs) == c.BASE
        and any(r["step"] == c.BASE and r["event"] == "checkpoint" for r in costs),
        "uncommitted parent ledger",
    )
    hours = max(r["hours"] for r in costs)
    check(hours >= meta["hours"] > 0, "missing billed history")
    return hours, refs


def summarize(out, recipe, plan):
    checkpoint = out / f"step-{c.PROFILE:06d}.pt"
    meta = read(checkpoint.with_suffix(".json"))
    check(
        meta["step"] == c.PROFILE
        and meta["tokens"] == c.TOKENS[c.PROFILE]
        and meta["long_execution"] == plan
        and meta["recipe"] == recipe.fixed()
        and meta["source"] == plan["base_sha256"]
        and sha(checkpoint) == meta["sha256"],
        "profile recovery checkpoint",
    )
    profile = verify_profile(out, meta, recipe, 1)
    names = (
        "replay-65536.json",
        "execution-65536.json",
        "profile-65536.json",
        "cost-profile-65536.json",
        f"step-{c.FIRST:06d}.json",
        f"step-{c.REPLAY:06d}.json",
        f"step-{c.PROFILE:06d}.json",
        f"dev-{c.PROFILE}.json",
    )
    for step in (c.FIRST, c.REPLAY):
        transition = read(out / f"step-{step:06d}.json")
        check(
            transition["step"] == step
            and transition["tokens"] == c.TOKENS[step]
            and transition["long_execution"] == plan
            and transition["recipe"] == recipe.fixed()
            and transition["release_sha256"] == meta["release_sha256"]
            and c.is_hash(transition["sha256"])
            and (out / f"step-{step:06d}.pt").is_file()
            and (step == c.FIRST or transition["replays"] == meta["replays"]),
            "transition checkpoint lineage",
        )
    dev = read(out / f"dev-{c.PROFILE}.json")
    verify_development(recipe, dev, WIDTH)
    return dict(
        version=c.VERSION,
        plan_sha256=c.digest(plan),
        step=c.PROFILE,
        tokens=c.TOKENS[c.PROFILE],
        checkpoint_sha256=meta["sha256"],
        profile=profile,
        files={n: sha(out / n) for n in names},
        timed_sha256=c.digest(timeline(out, c.PROFILE, recipe)[120:]),
        replay_verified=True,
        requires_external_review=True,
        promotion_131072=False,
    )


def verify_approval(out, recipe, plan, approval):
    path = out / "qualification-65536.json"
    check(
        c.is_hash(approval)
        and sha(path) == approval
        and read(path) == summarize(out, recipe, plan),
        "reviewed profile receipt required",
    )


def compare_profiles(items):
    """Rank only signatures sharing one parent, extension, objective and release."""
    check(len(items) >= 2, "at least two distinct policies")
    rows = []
    baseline = None
    seen = set()
    for plan, release, profile in items:
        execution = plan["execution"]
        key = c.digest(plan)
        check(
            c.is_hash(release)
            and profile["width"] == WIDTH
            and profile["stage"] == 1
            and profile["first"] == c.FIRST + 20
            and profile["last"] == c.PROFILE
            and profile["measured"] == 100
            and profile["warmup"] == 20
            and key not in seen,
            "mismatched or duplicate candidate",
        )
        seen.add(key)
        binding = ({k: v for k, v in plan.items() if k not in ("execution", "policy")}, release)
        if baseline is None:
            baseline = binding
        check(binding == baseline, "different parent or release")
        rows.append(dict(profile, id=key, execution=execution))
    rows.sort(key=lambda r: r["id"])
    winner = qualification.prefer(rows)
    return dict(preferred_plan_sha256=winner["id"], profiles=rows, requires_external_review=True)
