"""Public checkpoint interval clocks and budget anchors. No trainer imports."""

from math import fsum, isclose, isfinite
from pathlib import Path

from boundary_snapshot import report as snapshot
from continuity import constant
from efficiency_v4.cost import CAPS, CARDS, FLOOR, ROLES, STAGES, check
from phase_cost.curve import PINS, PROBES, STEPS
from restart_audit import HERE, file_hash, read

ROOT = Path(__file__).resolve().parents[1]
WORK = "74bed1b51330220a50c49e0c718fdebd5f40ff0372b5e041f15261cf8cf44e85"
BEFORE = {"finalist": 47.74, "reserve": 0.0}
QUALIFIED, PRIOR, BASE = 11002, 10882, 8954
ORIGINAL = {
    "F1": "3ced5f3b8cc570720f564833e19d736b094c000a224e263728a6b30082c68649",
    "F2": "b4ec321af46dd5da1cc6058a2973361933edf348410702ea25f1c0bd6af12985",
    "H1": "451845d9accccf7a5a885eaaf4704b19946f6241475284ecefb2eb987f004675",
    "H2": "ffd7d83f4c6e3561082d23b77dc842b4359be725dbf47dfc75bb61a61b7aa0e6",
}


def anchors():
    paid = read(HERE / "reservation.json", PINS["reservation.json"])["cost"]
    admission = read(HERE / "projection.json", PINS["projection.json"])
    caps = constant("ops/controller.py", "PHASE_HOURS")
    probes = constant("../../scripts/icml2027-cycle-four-follow.py", "PROBE_MINUTES")
    check(
        all(
            isclose(paid["before"][k], v, abs_tol=1e-10) and caps[k] == CAPS[k]
            for k, v in BEFORE.items()
        )
        and sum(caps.values()) == paid["campaign_limit"] == 7500
        and constant("ops/controller.py", "CAP") == len(ROLES) * CARDS == 32
        and admission["forecast"]["minimum_update_hours"] == FLOOR == 500
        and admission["inputs"]["admission"] == PINS["reservation.json"]
        and all(
            s.start + 119 == stop and probes[stop] == PROBES[s.width]
            for s, stop in zip(STAGES[2:], STEPS, strict=True)
        ),
        "contract changed",
    )
    rows = read(ROOT / "width_work/counts.json", WORK)["widths"]
    matrix, visits = {}, {}
    for stage in STAGES[1:]:
        row = rows[str(stage.width)]
        n = row["scheduled"]["positions"]
        check(n == stage.positions(stage.end), "width work geometry")
        matrix[stage.width] = {a: row["scheduled_matrix"][a]["nested"] / n for a in ROLES}
        visits[stage.width] = {
            a: row["two_plain_rank"][a[0]]["native"]["segment"] / (2 * stage.width) for a in ROLES
        }
    return (
        matrix,
        visits,
        admission["excluded_interrupted_optimizer_hours"],
        admission["verified_at_admission"],
    )


def records(reference=False):
    rows, hashes = {}, {}
    folder = snapshot.HERE / "evidence"
    check(folder.resolve() == folder, "redirected public evidence")
    for arm in ROLES:
        for stop in (BASE,) if reference else (BASE, PRIOR, QUALIFIED):
            path = folder / f"{arm}-{stop}.json"
            if stop != BASE and not path.exists() and not path.is_symlink():
                continue
            key = hashes[path.name] = file_hash(path)
            check(stop != BASE or ORIGINAL[arm] == key, "changed 65K reference")
            rows[arm, stop] = read(path, key)
    return rows, hashes


def observations(rows, excluded):
    """Use one common anchor width. Never pool 65K replacements with measured 131K rows."""
    check(
        set(rows) <= {(a, n) for a in ROLES for n in (BASE, PRIOR, QUALIFIED)}
        and all((a, BASE) in rows for a in ROLES),
        "incomplete or foreign baseline",
    )
    check(len({d["checkpoint"] for d in rows.values()}) == len(rows), "reused checkpoint")
    rates = {BASE: {}, QUALIFIED: {}}
    held, measured = [], {}
    for arm in ROLES:
        previous = None
        for step in (BASE, PRIOR, QUALIFIED):
            if (arm, step) not in rows:
                continue
            record = rows[arm, step]
            check(
                record["arm"] == arm
                and record["step"] == step
                and (step == BASE or (previous and previous["step"] == record["previous"])),
                "missing or wrong checkpoint link",
            )
            snapshot.verify(record, previous)
            interval = record["interval"]
            for value in (
                record["cumulative_trainer_gpu_hours"],
                record["cumulative_optimizer_gpu_hours"],
                interval["seconds"],
                interval["optimizer_gpu_hours"],
                interval["positions_per_second"],
            ):
                check(
                    type(value) in (int, float) and isfinite(value) and value > 0, "invalid clock"
                )
            if previous:
                trainer = (
                    record["cumulative_trainer_gpu_hours"]
                    - previous["cumulative_trainer_gpu_hours"]
                )
                check(
                    trainer + 1e-6 >= interval["optimizer_gpu_hours"],
                    "optimizer exceeds interval trainer",
                )
            if step == BASE:
                check(record["cumulative_trainer_gpu_hours"] >= 24, "pending 24-hour cost pin")
            if step == PRIOR:
                if not record["reported_gate"]:
                    held.append(arm)
                check(
                    all(
                        record["sidecars"][k] == previous["sidecars"][k]
                        for k in ("profile", "replay")
                    ),
                    "65K profile replaced",
                )
            else:
                rates[step][arm] = interval["positions_per_second"]
                if step == QUALIFIED:
                    check(
                        all(
                            record["sidecars"][k] != previous["sidecars"][k]
                            for k in ("profile", "replay")
                        ),
                        "131K reuses 65K profile",
                    )
                    measured[arm] = dict(
                        saved=interval["optimizer_gpu_hours"],
                        trainer_delta=trainer,
                        cumulative_saved=record["cumulative_optimizer_gpu_hours"],
                    )
            previous = record
    complete = len(measured) == len(ROLES)
    ceiling = None
    if complete:
        ceiling = fsum(v["cumulative_saved"] for v in measured.values()) - excluded
        check(ceiling > 0, "invalid interrupted deduction")
    return dict(
        missing_11002=sorted(set(ROLES) - set(measured)),
        held_10882=held,
        interval_131k=measured,
        rates_131k=rates[QUALIFIED],
        rates_65k=rates[BASE],
        historical_excluded=excluded,
        eligible_upper_bound_at_11002=ceiling,
        basis="131k_interval" if complete else "65k_matrix_sensitivity",
    )
