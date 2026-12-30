"""Offline staffing scenarios for the 14 outstanding screens on December 30.

The table splits *time limits*, not predicted or observed durations. No account,
scheduler client, private data, training checkpoint or locked suite is accessed.
"""

from hashlib import sha256
import json
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENTS.parents[1] / "results/icml2027"
PREFLIGHT = "2be47e9b30c1daa808dc666074c8219b80328928f658263412e814b1ca425b1e"
CAMPAIGN = "c7250cc4b1ae8b7dd4fbd68ccb2d024dab4aaa67bda477f53cc7e47ec7261a63"
SEED = "cdaf3c96fb7b841f49c3f3e1fc661c5fa12aece81508f1abc2a3a3451fa025f7"
PENDING = (10, 11, 12, 13, 15, 16, 18, 19, 20, 34, 35, 36, 37, 38)
POSITIONS = 512 * 32 * 16384


def need(ok):
    if not ok:
        raise ValueError("inconsistent December 30 planning inputs")


def pinned(path, digest):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == digest)
    return raw


def inventory():
    preflight = json.loads(pinned(RESULTS / "screens/preflight.json", PREFLIGHT))
    pinned(EXPERIMENTS / "campaign/matrix.py", CAMPAIGN)
    seed = json.loads(pinned(EXPERIMENTS / "configs/score-seed.json", SEED))
    need(seed["kind"] == "score" and seed["minutes"] == 90 and seed["id"] == "score-seed")
    catalog = json.loads(
        pinned(RESULTS / "objective/components.json", preflight["indices"]["components"])
    )
    need(
        catalog["seed"] == 42
        and catalog["objective"] == "a1r1-w5"
        and catalog["split"] == "development"
    )
    tasks = {}
    for name, receipt in sorted(catalog["recipes"].items()):
        number = int(name[1:3])
        if number in PENDING:
            params = catalog["counts"][name]["parameters"]
            need((number not in tasks) and abs(params / 200_000_000 - 1) <= 0.02)
            tasks[number] = dict(
                task=name,
                minutes=120 if number in (34, 35) else 75,
                parameters=params,
                positions=POSITIONS,
                recipe_sha256=receipt,
            )
    need(tuple(tasks) == PENDING)
    return [
        dict(task=seed["id"], minutes=seed["minutes"], recipe_sha256=SEED, positions=0),
        *tasks.values(),
    ]


def distribute(tasks, workers):
    """Enumerate feasible loads, retaining one concrete assignment per symmetric state."""
    need(type(workers) is int and 1 <= workers <= 4)
    names = [row["task"] for row in tasks]
    need(len(set(names)) == len(names) and len(names) >= workers)
    need(all(type(row["minutes"]) is int and row["minutes"] > 0 for row in tasks))
    states = {(0,) * workers: ((),) * workers}
    for row in sorted(tasks, key=lambda row: -row["minutes"]):
        updated = {}
        for state, groups in states.items():
            for i in range(workers):
                if i and state[i - 1] == state[i]:
                    continue
                placed = list(zip(state, groups, strict=True))
                placed[i] = state[i] + row["minutes"], (*groups[i], row["task"])
                costs, assignment = zip(*sorted(placed), strict=True)
                updated.setdefault(costs, assignment)
        states = updated
    best = min(states, key=lambda load: load[::-1])
    return {
        "minutes": max(best),
        "loads": list(best),
        "workers": [sorted(group, key=lambda k: k != "score-seed") for group in states[best]],
    }


def report():
    tasks = inventory()
    return dict(
        snapshot="2026-12-30T04:48:23Z",
        development_only=True,
        admission=False,
        live_allocations_known=False,
        cap=32,
        worker_size=8,
        priority=4,
        scheduler_reconciliation_required="S33",
        already_verified=23,
        remaining_positions=sum(t["positions"] for t in tasks),
        screen_h100_hours=sum(t["minutes"] for t in tasks[1:]) * 8 / 60,
        evaluation_h100_hours=tasks[0]["minutes"] * 8 / 60,
        tasks=tasks,
        assignments={str(k): distribute(tasks, k) for k in range(1, 5)},
    )


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2, sort_keys=True))
