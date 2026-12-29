"""Replay the ordered training-boundary checks, including the short 16K alignment update."""

import math
from data import TOTAL, TOKENIZER, check, schedule
from evaluation import controls, decision, development
from evaluation.long_context import digest, is_hash
from training.config import STARTS, ENDS, INVENTORY
from training.qualification import summarize


# An explicit schedule makes the comparison independent of future trainer defaults.
PLAN = (
    (16384, 8833, 32),
    (15936, 1, 16),
    (65536, 2048, 16),
    (131072, 512, 16),
    (262144, 256, 16),
    (524288, 128, 16),
)
CAPS = (16384, 65536, 131072, 262144, 524288)
EXPECTED_ENDS = (8834, 10882, 11394, 11650, 11778)
PROTOCOL = "ordered-development-v1"


def schedule_id():
    actual = tuple(schedule())
    expected = tuple(
        (0 if width == 15936 else CAPS.index(width), width, rows)
        for width, steps, rows in PLAN
        for _ in range(steps)
    )
    check(
        actual == expected == decision.STEPS
        and tuple(ENDS) == EXPECTED_ENDS
        and tuple(STARTS) == (1, *(i + 1 for i in ENDS[:-1]))
        and development.CAPS == CAPS
        and TOTAL == sum(n * b for _, n, b in actual) == 10**10,
        "training schedule changed",
    )
    return digest(actual)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _reconstruct(report, cap):
    """Recompute reported language and retrieval counts from the original private rows."""
    check(
        report["span"] == cap and report["retrieve"] is True and report["world"] == 8,
        "wrong stage development report",
    )
    api = controls if "family" in report else development
    shard = dict(report, world=1, rank=0)
    replay = api.aggregate([shard])
    for key in (
        "metrics",
        "domains",
        "rows",
        "trials",
        "constructed",
        "causal",
        "denoise",
        "first",
    ):
        check(replay[key] == report[key], "changed development aggregate")
    for trial in report["trials"]:
        slots = cap // (256 if cap == 524288 else 128) - 3
        p = 128 * int((0.5 + trial["id"] % 10) / 10 * slots)
        check(
            is_hash(trial["source"]) and trial["gap"] == cap - 40 - (p + 12),
            "changed development probe or gap",
        )
        if report["region_metric"] != "unavailable":
            check(
                trial["hit"] <= trial["shortlist_hit"] <= trial["candidate_hit"],
                "impossible development route",
            )
    for r in report["rows"] + report["constructed"]:
        check(is_hash(r["source"]) and is_hash(r["suffix"]), "missing natural or stream commitment")
        for side in ("short", "long"):
            check(
                _positive(r[side]["nll"])
                and (report["decoder"] != "diffusion" or _positive(r[side]["masked"])),
                "invalid per-document language loss",
            )
    return api


def _profile(row, index):
    cap = CAPS[index]
    profile, replay = row["profile"], row["replay"]
    timed = row["measurements"]
    check(
        all(
            x["batch"] == PLAN[0 if index == 0 else index + 1][2]
            and x["stage"] == index
            and _positive(x["hours"])
            for x in timed
        ),
        "profile exposure",
    )
    check(
        profile == summarize(timed, index)
        and profile["width"] == cap
        and _positive(profile["trainer_hours"])
        and _positive(profile["training_throughput"]),
        "unverified finite profile",
    )
    check(
        replay["step"] == STARTS[index] + 1
        and len(replay["checks"]) == 8
        and is_hash(replay["execution_sha256"])
        and replay["execution_sha256"] == row["execution_sha256"],
        "missing replay or execution receipt",
    )
    for rank in replay["checks"]:
        values = rank["loss_differences"]
        check(
            values.keys() == {"objective", "denoise", "answers", "router", "state_loss", "grad"}
            and type(rank["values"]) is int
            and rank["values"] > 0
            and all(
                type(x) in (int, float) and math.isfinite(x) and x >= 0
                for x in (rank["max_abs"], *values.values())
            ),
            "invalid replay statistics",
        )
    # This check is descriptive. Lack of an NVML reading is not a stage gate.
    return dict(
        measured=profile["measured"],
        throughput=profile["training_throughput"],
        peak_board_fraction=profile["peak_board_fraction"],
        safe_headroom=profile["peak_board_fraction"] < 0.968,
        mean_board_fraction=profile["mean_board_fraction"],
        mean_gpu_busy=profile["mean_gpu_busy"],
    )


def _gate(report, cap, refs):
    api = _reconstruct(report, cap)
    check(
        all(
            r["decoder"] == report["decoder"]
            and r.get("family") == report.get("family")
            and r["region_metric"] == report["region_metric"]
            for r in refs
        ),
        "changed architecture within a run",
    )
    passed = all(api.gate(report, ref) for ref in refs)
    domain = {}
    for d in development.DOMAINS:
        v = report["domains"][d]
        losses = ("nll", "masked") if report["decoder"] == "diffusion" else ("nll",)
        scores = {
            k: max(v["short"][k] / r["domains"][d]["short"][k] - 1 for r in refs) for k in losses
        }
        if d in development.DOMAINS[:2]:
            scores.update(region_count=v["region_hit"], net_count=v["net"])
        domain[d] = scores
    return dict(span=cap, passed=passed, domains=domain)


def review(packet, *, expected_sha256):
    """Review a complete chain or an observed prefix. No split is opened or job started."""
    check(
        digest(packet) == expected_sha256
        and packet["protocol"] == PROTOCOL
        and packet["schedule"] == schedule_id()
        and packet["tokenizer"] == TOKENIZER
        and packet["inventory"] == INVENTORY
        and type(packet["seed"]) is int
        and all(is_hash(packet[k]) for k in ("source", "variant", "order")),
        "unverified training chain",
    )
    first = packet["step128"]
    _reconstruct(first, CAPS[0])
    refs = [first]
    entries = packet["stages"]
    check(len(entries) <= len(CAPS), "too many stages")
    previous = set()
    checks = []
    probes = {}

    def keep_prompts(report):
        marks = [(r["domain"], r["id"], r["source"]) for r in report["trials"]]
        check(probes.setdefault(report["span"], marks) == marks, "changed repeated probes")

    keep_prompts(first)
    for i, row in enumerate(entries):
        cap, step = CAPS[i], ENDS[i]
        check(not checks or checks[-1]["passed"], "work continued past failed gate")
        check(
            row["width"] == cap
            and row["step"] == step
            and row["positions"] == decision.exposure(step)["positions"]
            and is_hash(row["checkpoint"])
            and row["checkpoint"] not in previous,
            "missing or out-of-order stage",
        )
        previous.add(row["checkpoint"])
        profile = _profile(row, i)
        report = row["development"]
        result = _gate(report, cap, refs)
        keep_prompts(report)
        extra = row.get("check_131072")
        # The current worker probes 128K before leaving 64K and checks it again
        # before leaving 262K. It does not run these if the stage itself fails.
        if result["passed"] and i in (1, 3):
            check(type(extra) is dict, "missing 128K boundary check")
            keep_prompts(extra)
            extra = _gate(extra, 131072, refs)
        else:
            check(extra is None, "unexpected 128K probe")
        ok = result["passed"] and (extra is None or extra["passed"])
        check(report["promotion"] is ok, "stage flag disagrees with development replay")
        checks.append(
            dict(
                step=step,
                width=cap,
                positions=row["positions"],
                profile=profile,
                boundary=result,
                check_131072=extra,
                passed=ok and profile["safe_headroom"],
            )
        )
        refs.append(report)
    complete = len(checks) == len(CAPS)
    return dict(
        protocol=PROTOCOL,
        checked=checks,
        complete=complete,
        passed=complete and all(r["passed"] for r in checks),
        stopped=bool(checks and not checks[-1]["passed"]),
        region_metric=first["region_metric"],
        review_required=True,
    )
