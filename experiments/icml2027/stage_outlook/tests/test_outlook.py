"""Reconstruct the opening cut, then extend it with synthetic public-style receipts."""

from copy import deepcopy
from math import ceil, fsum
from unittest import TestCase, mock

from boundary_snapshot import report as boundaries
import stage_account as ledger
from stage_outlook import CASES_USED, NEXT, ROLES, TRIALS, scenario, window
from stage_outlook.public import snapshot
import width_trace


class Outlook(TestCase):
    @classmethod
    def setUpClass(cls):
        data = ledger.read(ledger.ROOT / "stage_account/evidence.json")
        cls.base = {a: data[a][:3] for a in ROLES}
        for rows in cls.base.values():
            rows[-1]["billed_ms"] = None
        cls.records = {k: v for k, v in boundaries.report().items() if k[1] <= 11002}
        cls.traces = {k: v for k, v in width_trace.report()[0].items() if k[0] == 11002}

    def sample(self, steps=(11002,) * 4, opened=(), mutate=None):
        items, rows, traces = deepcopy((self.base, self.records, self.traces))
        for arm, step in zip(ROLES, steps, strict=True):
            prev = rows[arm, 11002]
            rate = traces[11002, arm]["profile"]["training_throughput"]
            for stop, w in list(TRIALS.items())[1:]:
                if stop > step and not (arm in opened and stop == NEXT.get(step)):
                    break
                if stop != 11394:
                    items[arm].append(
                        dict(
                            through=stop,
                            parent=prev["checkpoint"],
                            review="a" * 64,
                            minutes=window(w, rate)[1],
                            billed_ms=None,
                            evidence=ledger.digest([arm, stop]),
                        )
                    )
                if stop > step:
                    break
                count = 16 * w["width"] * w["updates"]
                # Deliberately different rates for all 120 updates and the last 100.
                seconds = count / 56000
                items[arm][-1]["billed_ms"] = ceil((seconds + 600) * 1000)
                side = dict(
                    prev["sidecars"],
                    previous=prev["sidecars"]["current"],
                    current=ledger.digest(["side", arm, stop]),
                )
                side.pop("extra", None)
                if stop == 11650:
                    side["extra"] = "1" * 64
                if w["probe"]:
                    rate = 57200
                    traces[stop, arm] = dict(
                        profile=dict(training_throughput=rate), drift_alarm=False
                    )
                    side.update(
                        profile=ledger.digest([arm, "profile", stop]),
                        replay=ledger.digest([arm, "replay", stop]),
                    )
                else:
                    rate = 56000
                rows[arm, stop] = prev = dict(
                    prev,
                    step=stop,
                    width=w["width"],
                    previous=prev["step"],
                    sensor_intervals=1,
                    previous_checkpoint=prev["checkpoint"],
                    checkpoint=ledger.digest(["pin", arm, stop]),
                    interval=dict(
                        prev["interval"],
                        seconds=seconds,
                        updates=w["updates"],
                        positions=count,
                        optimizer_gpu_hours=seconds / 450,
                        positions_per_second=56000,
                    ),
                    cumulative_optimizer_gpu_hours=prev["cumulative_optimizer_gpu_hours"]
                    + seconds / 450,
                    cumulative_trainer_gpu_hours=prev["cumulative_trainer_gpu_hours"]
                    + seconds / 450
                    + 1,
                    reported_gate=None if w["probe"] else True,
                    positions=prev["positions"] + count,
                    sidecars=side,
                )
        if mutate:
            mutate(items, rows, traces)
        with mock.patch.object(ledger, "meta", side_effect=lambda a, n: rows[a, n]):
            return snapshot(items, rows, traces, {})

    def check_cash(self, s, run):
        charged = s["charged"].copy()
        balance = s["eligible"]
        holds = {
            a: (NEXT[d["step"]], d["open_minutes"])
            for a, d in s["readers"].items()
            if d["open_minutes"]
        }
        for event in run["events"]:
            arm, stop, p = event["arm"], event["stop"], event["phase"]
            if event["action"] == "book":
                self.assertNotIn(arm, holds)
                holds[arm] = (stop, event["minutes"])
            elif event["action"] == "close":
                self.assertEqual(holds.pop(arm), (stop, event["minutes"]))
                charged[p] += event["charge"]
                balance += event["credit"]
                self.assertLessEqual(event["credit"], event["charge"])
                self.assertLessEqual(event["charge"], event["minutes"] / 7.5)
            held = sum(m for n, m in holds.values() if TRIALS[n]["phase"] == p) / 7.5
            self.assertAlmostEqual(event["eligible"], balance)
            self.assertAlmostEqual(event["charged"], charged[p])
            self.assertAlmostEqual(event["booked"], held)
            self.assertAlmostEqual(event["campaign_charged"], fsum(charged.values()))
            self.assertAlmostEqual(
                event["campaign_booked"],
                s["held"]["transfer"] + sum(m for n, m in holds.values()) / 7.5,
            )
            self.assertAlmostEqual(
                event["campaign_room"],
                sum(ledger.QUOTAS.values()) - event["campaign_booked"] - event["campaign_charged"],
            )
            self.assertLessEqual(charged[p] + held, ledger.QUOTAS[p])
            self.assertEqual(event["cards"], 8 * len(holds))
            self.assertLessEqual(event["cards"], 32)

    def test_initial_and_all_orders(self):
        s = self.sample()
        self.assertAlmostEqual(s["charged"]["finalist"], 88.78)
        self.assertAlmostEqual(s["eligible"], 317.4971775776535)
        self.assertAlmostEqual(s["held"]["finalist"], 205.2)
        for case in CASES_USED:
            value = scenario(s, case)
            for order in ("independent", "barrier"):
                self.check_cash(s, value[order])
        base = scenario(s, "illustrative")
        self.assertAlmostEqual(base["conditional_room"]["finalist"], 76.50677923)
        events = base["independent"]["events"]
        self.assertEqual(len([e for e in events if e["action"] == "close"]), 20)
        self.assertEqual([e["preferred"] for e in events[:4]], [379, 382, 386, 392])
        self.assertAlmostEqual(events[-1]["eligible"], base["conditional_clock"])
        self.assertEqual(events[-1]["cards"], 0)

    def test_separate_phase_and_window_rates(self):
        s = self.sample((11394,) * 4)
        out = scenario(s, "illustrative")
        for width, phase, fixed in ((262144, "finalist", 38), (524288, "reserve", 52.5)):
            # One billion binary positions plus 5 percent and 6.2 replay steps per worker.
            usable = (ledger.QUOTAS[phase] - s["charged"][phase]) * 450 - 4 * fixed * 60
            self.assertAlmostEqual(
                out["minimum_phase_rate"][width], 4 * (1.05 * 2**30 + 6.2 * 16 * width) / usable
            )
        opening = next(e for e in out["independent"]["events"] if e["stop"] == 11770)
        required = (120 * 1.05 + 4.2) * 16 * 524288 / ((510 - 24.5) * 60)
        self.assertAlmostEqual(opening["minimum_rate"], required)
        self.assertGreater(required, out["minimum_phase_rate"][524288])

    def test_wait_then_room_and_timing_conflicts(self):
        s = self.sample()
        run = scenario(s, "slower_later")["independent"]
        h2 = [e for e in run["events"] if (e["arm"], e["stop"]) == ("H2", 11650)]
        self.assertEqual([e["action"] for e in h2], ["wait", "book", "close"])
        self.assertEqual((h2[0]["limit"], h2[1]["minutes"]), (189, 288))
        self.assertLess(h2[0]["elapsed_min"], h2[1]["elapsed_min"])
        self.assertEqual(run["events"][-1]["stop"], 11770)
        for case, step in (("slower_later", 11770), ("higher_overhead", 11778)):
            out = scenario(s, case)
            self.assertGreater(min(out["conditional_room"].values()), 0)
            e = out["independent"]["events"][-1]
            self.assertEqual((e["action"], e["stop"]), ("timeout", step))
            self.assertGreater(e["booked"], 0)

    def test_generated_closed_widths(self):
        for n in (11394, 11514, 11650, 11770, 11778):
            s = self.sample((n,) * 4)
            self.assertEqual(fsum(s["held"].values()), 0)
            self.assertEqual(s["readers"]["H2"]["rate"], 57200 if TRIALS[n]["probe"] else 56000)
            run = scenario(s, "illustrative")["independent"]
            self.check_cash(s, run)
            self.assertEqual(run["status"], "complete")
            self.assertTrue(all(e["stop"] > n for e in run["events"]))
            if n == 11514:
                self.assertEqual(
                    run["events"][0]["minutes"], ceil(45 + 1.45 * 570425344 / 57200 / 60)
                )
            if n == 11778:
                self.assertEqual(run["events"], [])

    def test_mixed_open_stops(self):
        s = self.sample((11650, 11514, 11394, 11002), opened=ROLES)
        self.assertEqual(s["held"]["reserve"], 68)
        for order in ("independent", "barrier"):
            run = scenario(s, "illustrative")[order]
            self.check_cash(s, run)
            self.assertEqual(run["status"], "complete")
            self.assertEqual([e["stop"] for e in run["events"][:4]], [11770, 11650, 11514, 11394])

    def test_separate_limits(self):
        s = self.sample((11394,) * 4)
        s["charged"]["finalist"] = 468
        run = scenario(s, "illustrative")["independent"]
        self.assertEqual(run["status"], "phase shortfall")
        self.assertTrue(all(e["action"] == "wait" and not e["cards"] for e in run["events"]))
        s = self.sample()
        s["eligible"] = 0
        self.assertEqual(scenario(s, "illustrative")["independent"]["status"], "clock shortfall")
        s["held"]["finalist"] += 5
        with self.assertRaisesRegex(ValueError, "inconsistent opening"):
            scenario(s, "illustrative")

    def test_reject_disputed_inputs(self):
        for mutate in (
            lambda i, r, t: i["F2"][2].update(review="f" * 64),
            lambda i, r, t: i["F2"][-1].update(minutes=301),
            lambda i, r, t: t[11002, "F1"]["profile"].update(training_throughput=59542),
            lambda i, r, t: t.pop((11514, "H1")),
            lambda i, r, t: t[11514, "H1"].update(drift_alarm=True),
            lambda i, r, t: r["F1", 11394].update(reported_gate=False),
        ):
            with self.assertRaises(ValueError):
                self.sample((11514,) * 4, mutate=mutate)

    def test_reader_end_and_failed_gate(self):
        s = self.sample((11778,) * 4)
        s["held"]["transfer"] = 32 * 2870 / 60
        out = scenario(s, "illustrative")
        planned = out["conditional_campaign"]
        opening = fsum(s["charged"].values()) + s["held"]["transfer"]
        self.assertAlmostEqual(planned["exposure"], opening)
        self.assertAlmostEqual(planned["room"], 7500 - opening)
        self.assertEqual(out["minimum_phase_rate"], {})
        for order in ("barrier", "independent"):
            run = out[order]
            self.assertEqual(run["events"], [])
            self.assertEqual(run["status"], "complete")
            self.assertIsNone(run["mean_cards"])
            self.assertAlmostEqual(run["peak_campaign"], opening)
        s["readers"]["F1"]["open_minutes"] = 90
        with self.assertRaisesRegex(ValueError, "last reader step"):
            scenario(s, "illustrative")
        for step in (11650, 11778):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "development gate"):
                self.sample(
                    (step,) * 4, mutate=lambda i, r, t: r["F2", step].update(reported_gate=False)
                )

    def test_original_booking_room_includes_transfer(self):
        s = self.sample((11394,) * 4)
        # Stress only the campaign branch with a hypothetical tighter aggregate cap.
        transfer = 32 * 2870 / 60
        cap = fsum(s["charged"].values()) + transfer + 39
        with mock.patch("stage_outlook.CAMPAIGN_LIMIT", cap):
            self.assertEqual(scenario(s, "illustrative")["independent"]["status"], "complete")
            s["held"]["transfer"] = transfer
            run = scenario(s, "illustrative")["independent"]
            self.assertTrue(run["events"])
            self.assertEqual(run["status"], "campaign shortfall")
            for event in run["events"]:
                self.assertEqual(event["action"], "wait")
                self.assertEqual(event["cards"], 0)
                self.assertAlmostEqual(event["campaign_room"], 39)
                self.assertAlmostEqual(event["campaign_booked"], transfer)
