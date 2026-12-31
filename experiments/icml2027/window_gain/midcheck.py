"""Cross-check public paired language and timing evidence without private records."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM = ("F1", "F2", "H1", "H2")
PAIRS = (("F2", "F1"), ("H1", "F2"), ("H2", "H1"))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    need(path.is_file() and not path.is_symlink(), "missing evidence")
    return json.loads(path.read_bytes())


def equal(left, right):
    need(math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12), "aggregate drift")


def audit(profile, paired, steady, cumulative):
    step = paired["step"]
    need(
        8954 < step < 10882
        and step % 128 == 0
        and paired["training_width"] == 65536
        and paired["scoring_width"] == 16384
        and paired["split"] == "development"
        and paired["draws"] == 10000
        and paired["seed"] == steady["seed"] == 42
        and step == steady["through"] == cumulative["through"]
        and steady["cards_per_job"] == 8,
        "wrong comparison",
    )
    need(
        set(paired["readers"])
        == set(steady["arms"])
        == set(cumulative["measured"])
        == set(ARM)
        and len({x["checkpoint"] for x in paired["readers"].values()}) == 4
        and len({x["corpus"] for x in paired["readers"].values()}) == 1,
        "reader pairing",
    )
    scores = paired["contrasts"]
    anchor = profile["results"]["ordinary"]["metrics"]["nll"]
    for r in list(scores.values()) + list(anchor.values()):
        need(
            set(r["by_domain"]) == {"chinese", "english", "math", "qa"},
            "domain mismatch",
        )
        equal(math.fsum(r["by_domain"].values()) / 4, r["mean"])
        lo, hi = r["ci95"]
        need(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "invalid interval")
    for arm in ARM:
        linked = paired["readers"][arm]
        window = steady["arms"][arm]
        data = cumulative["measured"][arm]
        need(
            linked["checkpoint"] == window["checkpoint"]
            and linked["hours"]
            == window["through_trainer_hours"]
            == data["trainer_hours"]
            and data["positions"]
            == paired["positions"]
            == window["through_positions"]
            == 4631290880 + (step - 8834) * 1048576
            and data["source"] == window["source"]
            and data["release"] == window["release"]
            and data["stages"]["65536"]["credited_updates"] == step - 8834
            and window["last"] == step
            and window["first"] == step - 127
            and window["positions"] == 128 * 1048576
            and window["stage"] == 1,
            "timing and training mismatch",
        )
        equal(window["through_credited_hours"], data["credited_hours"])
        equal(window["hours"], window["mean_seconds"] * 128 * 8 / 3600)
        equal(window["positions_per_second"], 1048576 / window["mean_seconds"])
        for key in [None, *scores[arm + "_16K"]["by_domain"]]:

            def at(r):
                return r["mean"] if key is None else r["by_domain"][key]

            equal(
                at(anchor[arm + "_full"]) - at(scores[arm + "_16K"]),
                at(scores[arm + "_since_profile"]),
            )
            for left, right in PAIRS:
                if left != arm:
                    continue
                name = left + "_vs_" + right
                equal(
                    at(scores[right + "_16K"]) - at(scores[left + "_16K"]),
                    at(scores[name]),
                )
                equal(
                    at(scores[left + "_context"]) - at(scores[right + "_context"]),
                    at(scores[name + "_context"]),
                )
    for field in ("credited_hours", "trainer_hours"):
        equal(
            steady[field], math.fsum(r[field] for r in cumulative["measured"].values())
        )


def verify(step):
    base = HERE / "evidence" / "windows-8954.json"
    report = read(HERE / "evidence" / f"ordinary-{step}.json")
    prefix = HERE.parent / "efficiency_v4"
    steady = read(prefix / f"steady-{step}.json")
    source = json.dumps(
        [sha(HERE / f) for f in ("__init__.py", "progression.py")],
        separators=(",", ":"),
    ).encode()
    need(
        report["step"] == step
        and report["reference"] == sha(base)
        and report["implementation"] == hashlib.sha256(source).hexdigest(),
        "source drift",
    )
    audit(read(base), report, steady, read(prefix / f"through-{step}.json"))
    return step, report["positions"], steady["credited_hours"]


if __name__ == "__main__":
    steps = sorted(
        int(p.stem.split("-")[-1]) for p in (HERE / "evidence").glob("ordinary-*.json")
    )
    need(
        steps and steps[0] == 9088 and steps == list(range(9088, steps[-1] + 1, 128)),
        "missing snapshot",
    )
    for step in steps:
        print("%d matched at %d positions and %.3f saved optimizer H100-hours" % verify(step))
