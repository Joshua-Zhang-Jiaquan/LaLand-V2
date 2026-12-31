"""Synchronized optimizer time and future cost under explicit rate assumptions."""

from dataclasses import dataclass
from math import fsum, isfinite

ROLES = ("F1", "F2", "H1", "H2")
CAPS = {"screen": 900, "finalist": 500, "reserve": 700}
CARDS = 8
FLOOR = 500


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Stage:
    width: int
    start: int
    end: int
    bucket: str

    @property
    def batch(self):
        return 32 if self.start == 1 else 16

    def positions(self, through):
        count = max(0, min(through, self.end) - self.start + 1)
        if self.start == 1 and through >= self.end:
            return (count - 1) * self.width * self.batch + 15936 * 16
        return count * self.width * self.batch


# Mirror the audited schedule instead of importing a training runtime.
STAGES = (
    Stage(16384, 1, 8834, "screen"),
    Stage(65536, 8835, 10882, "screen"),
    Stage(131072, 10883, 11394, "finalist"),
    Stage(262144, 11395, 11650, "finalist"),
    Stage(524288, 11651, 11778, "reserve"),
)


def project(roles, through, *, available=None, billed_ratio=1.0):
    """Estimate remaining increments only. No scheduler charge is inferred from a clock."""
    check(set(roles) == set(ROLES), "incomplete comparison")
    check(1 <= billed_ratio < float("inf"), "invalid billed/update ratio")
    if available is not None:
        check(
            set(available) == set(CAPS) and all(0 <= available[b] <= CAPS[b] for b in CAPS),
            "invalid remaining budgets",
        )
    known = [s for s in STAGES if s.start + 119 <= through]
    check(known and through <= known[-1].end, "stop after a complete matched profile")
    measured = fsum(r["credited_hours"] for r in roles.values())
    fixed, unknown = dict.fromkeys(CAPS, 0.0), dict.fromkeys(CAPS, 0.0)
    stages = {}
    future = 0
    for s in STAGES:
        n = s.positions(s.end) - s.positions(through)
        if not n:
            continue
        # Use the last matched profile only for forecasts. A measured stage's
        # unexecuted tail uses its own measured rate in every scenario.
        source = known[-1].width
        per_role = {}
        for role, obs in roles.items():
            rate = obs["stages"][source]["profile_positions_per_second"]
            check(rate > 0 and isfinite(rate), "invalid rate")
            per_role[role] = n / rate * CARDS / 3600
        dest = fixed if s in known else unknown
        dest[s.bucket] += fsum(per_role.values())
        if s not in known:
            future += n * len(roles)
        stages[s.width] = dict(
            phase=s.bucket,
            remaining_positions_per_arm=n,
            source_profile_width=source,
            extrapolated_width=s not in known,
            baseline_remaining_update_hours=per_role,
        )
    baseline = measured + fsum(fixed.values())
    extra = fsum(unknown.values())
    gap = max(0, FLOOR - baseline)
    scenarios = []
    for factor in (1, 2, 3, 4, 8) if extra else (1,):
        updates = {b: fixed[b] + unknown[b] * factor for b in CAPS}
        billed = {b: u * billed_ratio for b, u in updates.items()}
        scenarios.append(
            dict(
                unprofiled_time_factor=factor,
                projected_total_update_hours=measured + fsum(updates.values()),
                remaining_update_hours=updates,
                remaining_ideal_barrier_hours=fsum(
                    max(stage["baseline_remaining_update_hours"].values())
                    / CARDS
                    * (factor if stage["extrapolated_width"] else 1)
                    for stage in stages.values()
                ),
                projected_remaining_billed_hours=billed,
                projected_margin_hours=(
                    {b: available[b] - billed[b] for b in CAPS} if available is not None else None
                ),
            )
        )
    return dict(
        observed_update_hours=measured,
        minimum_update_hours=FLOOR,
        observed_floor_met=measured >= FLOOR,
        positions_unprofiled=future,
        unprofiled_break_even_time_factor=gap / extra if extra else None,
        unprofiled_break_even_positions_per_second_per_worker=(
            future * CARDS / (3600 * gap) if future and gap else None
        ),
        remaining_stages=stages,
        phase_caps=CAPS,
        supplied_phase_headroom=available,
        assumed_remaining_billed_to_update_ratio=billed_ratio,
        scenarios=scenarios,
    )
