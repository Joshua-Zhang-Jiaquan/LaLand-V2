"""Synthetic future intervals and receipt arithmetic. Public aggregates only."""

import math
from unittest import TestCase, mock

from boundary_snapshot import positions
from restart_audit import digest
from width_forecast import CASES, ROLES, Case, allowance, cost, reservation, schedule
from width_forecast.__main__ import report
from width_forecast.evidence import observations, records


def generated():
    rows, _ = records(reference=True)
    for i, arm in enumerate(ROLES):
        prev = rows[arm, 8954]
        for step, rate in [(10882, 73000), (11002, 56500 + i * 500)]:
            warm = step == 11002
            count = positions(step) - prev["positions"]
            seconds = count / rate
            hours = seconds / 450
            side = dict(
                prev["sidecars"],
                previous=prev["sidecars"]["current"],
                current=digest([arm, step, "sidecar"]),
            )
            if warm:
                del side["extra"]
                side.update(
                    profile=digest([arm, step, "profile"]), replay=digest([arm, step, "replay"])
                )
            else:
                side["extra"] = digest([arm, step, "extra"])
            prev = rows[arm, step] = dict(
                prev,
                step=step,
                previous=prev["step"],
                width=131072 if warm else 65536,
                positions=positions(step),
                checkpoint=digest([arm, step]),
                previous_checkpoint=prev["checkpoint"],
                reported_gate=None if warm else True,
                interval=dict(
                    prev["interval"],
                    positions=count,
                    updates=step - prev["step"],
                    seconds=seconds,
                    positions_per_second=rate,
                    optimizer_gpu_hours=hours,
                ),
                cumulative_optimizer_gpu_hours=prev["cumulative_optimizer_gpu_hours"] + hours,
                cumulative_trainer_gpu_hours=prev["cumulative_trainer_gpu_hours"] + hours + 1,
                sidecars=side,
            )
    return rows


def synthetic(rows, charge=None):
    with mock.patch("width_forecast.__main__.records", return_value=(rows, {})):
        return report(qualification_paid=charge)


class TestForecast(TestCase):
    def test_cadence(self):
        waves = schedule()
        self.assertEqual([r["updates"] for r in waves], [120, 392, 120, 136, 120, 8])
        self.assertEqual([len(r["saves"]) for r in waves], [3, 5, 3, 3, 3, 2])
        self.assertEqual([len(r["text"]) for r in waves], [0, 4, 0, 2, 0, 1])
        self.assertEqual(waves[3]["full"], [262144, 131072])
        self.assertEqual(
            sum(r["updates"] * 16 * r["width"] for r in waves[1:]), 10**10 - positions(11002)
        )

    def test_partial_keeps_baseline(self):
        rows = generated()
        del rows["H2", 11002]
        partial = synthetic(rows)
        initial = report(reference=True)
        self.assertEqual(partial["observations"]["missing_11002"], ["H2"])
        self.assertIsNone(partial["observations"]["eligible_upper_bound_at_11002"])
        self.assertEqual(partial["reference_rates"], initial["reference_rates"])
        with self.assertRaises(ValueError):
            synthetic(rows, 60)
        rows["H2", 10882]["reported_gate"] = False
        self.assertFalse(synthetic(rows)["scenarios"])

    def test_corrupt_chains(self):
        for bad in ("gap", "hold", "wrong-clock", "parent", "replay", "nonfinite"):
            rows = generated()
            s = rows["F1", 11002]
            prior = rows["F1", 10882]
            if bad == "gap":
                del rows["F1", 10882]
            if bad == "hold":
                prior["reported_gate"] = False
            if bad == "wrong-clock":
                s["cumulative_trainer_gpu_hours"] = prior["cumulative_trainer_gpu_hours"] + 1
            if bad == "parent":
                s["previous_checkpoint"] = "0" * 64
            if bad == "replay":
                s["sidecars"]["replay"] = prior["sidecars"]["replay"]
            if bad == "nonfinite":
                s["interval"]["seconds"] = math.inf
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                observations(rows, 98.5)

    def test_four_complete(self):
        rows = generated()
        r = synthetic(rows, 60)
        self.assertEqual(r["budget"]["conditional_room"], dict(finalist=392.26, reserve=700))
        self.assertIsNone(r["budget"]["assumed_profile_hold"])
        self.assertEqual(r["observations"]["basis"], "131k_interval")
        for arm in ROLES:
            self.assertAlmostEqual(
                r["reference_rates"][131072][arm],
                rows[arm, 11002]["interval"]["positions_per_second"],
            )
        expected = (
            sum(rows[a, 11002]["cumulative_optimizer_gpu_hours"] for a in ROLES) - 98.56107350927806
        )
        self.assertAlmostEqual(expected, r["observations"]["eligible_upper_bound_at_11002"])
        for name, v in r["scenarios"].items():
            self.assertNotIn("11002", v["waves"])
            self.assertAlmostEqual(
                v["conditional_end_eligible_ceiling"], expected + v["projected_future_saved"]
            )
            head = v["waves"]["11394"]
            self.assertAlmostEqual(v["waves"]["11514"]["phase_hours_before"], 392.26 - head["paid"])
            self.assertAlmostEqual(
                v["phase_margin"]["finalist"],
                392.26 - sum(v["waves"][key]["paid"] for key in ("11394", "11514", "11650")),
            )
        for amount in [True, 0, math.inf, math.nan, -1, 2]:
            with self.assertRaises(ValueError):
                allowance(r["observations"], amount)

    def test_paid_and_saved(self):
        rates = {k: 60000 for k in ROLES}
        first, tail, *_ = schedule()
        ideal = cost(first, Case(replay=False), rates)
        self.assertEqual(ideal["paid"], ideal["saved"])
        t = 16 * 131072 / 60000
        self.assertAlmostEqual(
            cost(first, Case(), rates)["paid"] - ideal["paid"], 4.2 * t / 3600 * 32
        )
        self.assertAlmostEqual(cost(tail, Case(), rates)["paid"], 394 * t / 3600 * 32)
        stress = cost(first, CASES["higher_overhead"], rates)
        self.assertAlmostEqual(stress["worst_seconds"], t * (120 * 1.15 + 4.2) + 60 * (5 + 3 + 10))
        with self.assertRaises(ValueError):
            Case(full=-1)
        with self.assertRaises(ValueError):
            cost(tail, Case(), {**rates, "F1": True})

    def test_reservation_and_reconciliation(self):
        stage = schedule()[2]
        calculated = cost(stage, Case(), dict.fromkeys(ROLES, 50000))
        self.assertIsNone(reservation(stage, calculated, 160.09)["candidate_minutes"])
        self.assertEqual(reservation(stage, calculated, 160.11)["candidate_hours"], 160)
        scenarios = report(reference=True)["scenarios"]
        self.assertIn("reservation_11650", scenarios["slower_later"]["model_conflicts"])
        costly = scenarios["higher_overhead"]
        self.assertGreater(costly["phase_margin"]["reserve"], 0)
        self.assertIn("duration_11778", costly["model_conflicts"])

    def test_thresholds(self):
        ref = report(reference=True)
        self.assertEqual(ref["budget"]["assumed_profile_hold"], 96)
        room = ref["budget"]["conditional_room"]
        for name, v in ref["scenarios"].items():
            case = CASES.get(name, CASES["illustrative"])
            for phase in room:
                target = v["equal_rate_minimum"][phase]
                bills = [
                    cost(w, case, dict.fromkeys(ROLES, target))["paid"]
                    for w in schedule()[1:]
                    if w["phase"] == phase
                ]
                self.assertAlmostEqual(sum(bills), room[phase])
            for width, result in v["widths"].items():
                rate = result["minimum_rate_given_peer"]
                charges = [
                    (
                        cost(w, case, dict.fromkeys(ROLES, rate))["paid"]
                        if w["width"] == int(width)
                        else v["waves"][str(w["stop"])]["paid"]
                    )
                    for w in schedule()[1:]
                    if w["phase"] == result["phase"]
                ]
                self.assertAlmostEqual(sum(charges), room[result["phase"]])

    def test_reference_tables(self):
        from pathlib import Path

        text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
        scenarios = report(reference=True)["scenarios"]
        study = scenarios["illustrative"]
        for v in scenarios.values():
            row = (
                f"| {v['equal_rate_minimum']['finalist']:,.0f} | {v['phase_margin']['finalist']:.2f} | "
                f"{v['phase_margin']['reserve']:.2f} | {v['qualification_reference']['max_paid_for_finalist_budget']:.2f} |"
            )
            self.assertIn(row.replace("-", "−"), text)
        for wave in schedule():
            n = wave["width"]
            stop = wave["stop"]
            row = study["waves"].get(str(stop))
            if row is None:
                threshold = "already allowed"
                minutes = 180
                required = study["qualification_reference"]["rate_for_probe"]
            else:
                threshold = f"{study['widths'][str(n)]['minimum_rate_given_peer']:,.0f}"
                minutes = row["candidate_minutes"]
                required = row["rate_for_fixed_minutes"]
            self.assertIn(
                f"| {stop:,} | {wave['updates']} | {16*n*wave['updates']:,} | "
                f"{threshold} | {minutes} | {required:,.0f} |",
                text,
            )

    def test_paid_replaces_only_hold(self):
        rows = generated()
        one = synthetic(rows)
        two = synthetic(rows, 54)
        self.assertNotIn("constant_entry_time", one["scenarios"])
        for name, x in one["scenarios"].items():
            y = two["scenarios"][name]
            self.assertAlmostEqual(
                y["phase_margin"]["finalist"] - x["phase_margin"]["finalist"], 42
            )
            self.assertEqual(y["phase_margin"]["reserve"], x["phase_margin"]["reserve"])
            self.assertEqual(y["projected_future_saved"], x["projected_future_saved"])
            self.assertEqual(y["qualification_reference"], x["qualification_reference"])
