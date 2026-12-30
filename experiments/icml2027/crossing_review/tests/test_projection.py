"""Synthetic trainer clocks for the Phase C read-only projection."""

import copy
import json
import math
import unittest

from crossing_review.projection import project


_UNIT = 1 / 512


def _inputs(step=512, **kwargs):
    return {
        "rate": dict(
            start=1.0,
            ordinary=_UNIT,
            evaluation=8 * _UNIT,
            save=2 * _UNIT,
            final=24 * _UNIT,
            preparation=0.0,
        ),
        "hours": [i * _UNIT for i in range(1, step + 1)],
        "published": list(range(512, step + 1, 128)),
        "target": 1.25,
        **kwargs,
    }


class Projection(unittest.TestCase):
    def test_regular_grid_and_terminal(self):
        packet = _inputs(published=[1, 2, 199, 512])
        frozen = copy.deepcopy(packet)
        report = project(**packet)
        self.assertEqual(packet, frozen)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertFalse(report["evidence"])
        self.assertEqual(report["status"], "projected_match")
        self.assertIsNone(report["first_publication"])
        self.assertIsNone(report["pause_range"])
        self.assertEqual(len(report["boundaries"]), 12)
        self.assertEqual(report["next_update"]["total_hours"], 513 * _UNIT)
        self.assertEqual(report["projected_crossing"], report["next_grid"])
        self.assertEqual(report["next_grid"]["total_hours"], (640 + 8) * _UNIT)
        self.assertEqual(report["boundaries"][1]["total_hours"], (768 + 16 + 2) * _UNIT)
        end = report["boundaries"][-1]
        self.assertEqual(end["step"], 2048)
        self.assertEqual(end["kind"], "phase_end")
        self.assertEqual(end["total_hours"], (2048 + 11 * (8 + 2) + 24) * _UNIT)

    def test_prepare_once_exit_and_restart(self):
        packet = _inputs(target=1.75, restart_hours=0.25)
        packet["rate"].update(start=1.375, preparation=0.25)
        report = project(**packet)
        self.assertEqual(report, project(**packet, exit_hours=1.125))
        self.assertEqual(report["current"]["total_hours"], 1.25)
        self.assertEqual(report["initial_save_hours"], 0)
        self.assertEqual(report["next_update"]["trainer_hours"], 1.375 + _UNIT)
        self.assertEqual(report["next_update"]["total_hours"], 1.625 + _UNIT)
        self.assertEqual(report["next_grid"]["total_hours"], 1.625 + 136 * _UNIT)
        self.assertEqual(report["pause_range"]["first_step"], 576)

    def test_pending_and_accounted_write(self):
        packet = _inputs(640, target=1.75)
        report = project(**packet)
        self.assertEqual(report["initial_save_hours"], 2 * _UNIT)
        self.assertEqual(report["next_update"]["total_hours"], 643 * _UNIT)
        self.assertEqual(report["next_update"]["save_before_hours"], 2 * _UNIT)
        finished = project(**packet, exit_hours=650 * _UNIT, restart_hours=5 * _UNIT)
        self.assertEqual(finished["initial_save_hours"], 0)
        self.assertEqual(finished["next_update"]["total_hours"], 656 * _UNIT)
        saving = project(**{**packet, "published": [512]}, pending=True)
        self.assertEqual(saving["next_update"], report["next_update"])
        self.assertEqual(project(**_inputs(641))["initial_save_hours"], 0)

    def test_pause_options_before_first_mandatory_publication(self):
        report = project(**_inputs(target=1.125))
        self.assertEqual(report["status"], "pause_window_only")
        self.assertFalse(report["projected_crossing"]["within_target"])
        pause = report["pause_range"]
        self.assertEqual((pause["first_step"], pause["last_step"], pause["count"]), (576, 587, 12))
        self.assertEqual(pause["span_seconds"], 11 * _UNIT * 450)
        self.assertEqual(pause["first"]["kind"], "off_grid_pause")
        self.assertEqual(pause["first"]["validation_hours"], 0)
        self.assertEqual(pause["first"]["lower_margin_seconds"], 0)
        self.assertAlmostEqual(pause["first"]["slack_seconds"], 1.125 * 0.02 * 450)
        # No later pause can supersede an in-window publication.
        report = project(**_inputs(target=1.265625))
        self.assertEqual(report["next_grid"]["lower_margin_seconds"], 0)
        self.assertIsNone(report["pause_range"])
        report = project(**_inputs(580, target=1.125))
        self.assertEqual(report["pause_range"]["first_step"], 581)

    def test_observed_off_grid_is_binding(self):
        packet = _inputs(650, target=1.125, published=[512, 576, 640])
        result = project(**packet)
        self.assertEqual(result["status"], "observed_within_target")
        self.assertEqual(result["first_publication"]["step"], 576)
        self.assertEqual(result["first_publication"]["lower_margin_seconds"], 0)
        self.assertIsNone(result["projected_crossing"])
        self.assertIsNone(result["pause_range"])
        packet["published"] = [512, 590, 640]
        result = project(**packet)
        self.assertEqual(result["status"], "disqualified_late")
        self.assertEqual(result["first_publication"]["step"], 590)
        self.assertLess(result["first_publication"]["slack_seconds"], 0)

    def test_strict_upper_and_teacher(self):
        packet = _inputs(640, target=1.5)
        packet["rate"].update(start=1.25, preparation=0.25)
        upper = packet["target"] * 1.02
        packet["hours"][-1] = upper - 0.25
        report = project(**packet)
        self.assertEqual(report["status"], "observed_within_target")
        self.assertEqual(report["first_publication"]["slack_seconds"], 0)
        packet["hours"][-1] = math.nextafter(upper, math.inf) - 0.25
        self.assertEqual(project(**packet)["status"], "disqualified_late")

    def test_in_flight_publication_is_provisional(self):
        packet = _inputs(640, published=[512], pending=True)
        report = project(**packet)
        self.assertEqual(report["status"], "pending_publication")
        self.assertIsNone(report["first_publication"])
        self.assertEqual(report["projected_crossing"]["kind"], "pending")
        self.assertIsNone(report["pause_range"])
        packet = _inputs(590, target=1.125)
        self.assertEqual(project(**packet)["status"], "window_exhausted")

    def test_unconsumed_alarm_checks_student_before_validation(self):
        packet = _inputs(alarm_seen=False, target=1.25)
        packet["rate"].update(start=1.125, preparation=0.25)
        packet["hours"] = [x * 0.875 for x in packet["hours"]]
        report = project(**packet)
        alarm = report["projected_crossing"]
        self.assertEqual(alarm["step"], 576)
        self.assertEqual(alarm["kind"], "alarm")
        self.assertEqual(alarm["total_hours"], 1.25 + 24 * _UNIT)
        self.assertEqual(report["status"], "projected_miss")
        self.assertEqual(report["next_grid"]["total_hours"], 1.125 + (128 + 24 + 2 + 8) * _UNIT)
        self.assertEqual(len(report["boundaries"]), 13)
        # Coincident alarm and grid trigger one full validation.
        packet["hours"] = [i * _UNIT * 0.75 for i in range(1, 513)]
        packet["rate"]["start"] = 1.0
        together = project(**packet)
        self.assertEqual(together["next_grid"]["kind"], "alarm")
        self.assertEqual(together["next_grid"]["total_hours"], 1.25 + 24 * _UNIT)
        self.assertEqual(len(together["boundaries"]), 12)

    def test_crossing_during_validation_defers_alarm(self):
        packet = _inputs(640, alarm_seen=False, target=1.03125)
        packet["hours"] = [i * _UNIT * 0.75 for i in range(1, 641)]
        packet["hours"][-1] = 1 + _UNIT
        packet["rate"]["start"] = 0.75
        report = project(**packet)
        self.assertEqual(report["next_update"]["kind"], "alarm")
        self.assertEqual(report["next_update"]["total_hours"], 1 + (1 + 2 + 1 + 24) * _UNIT)

    def test_alarm_publication_may_follow_logging(self):
        packet = _inputs(600, target=1.125)
        packet["hours"] = [i / 540 for i in range(1, 601)]
        packet["rate"]["start"] = 512 / 540
        with self.assertRaises(ValueError):
            project(**packet)
        for publication in (540, 541):
            packet["published"] = [512, publication]
            self.assertIsNone(project(**packet)["first_publication"])
        packet["published"] = [512, 542]
        with self.assertRaises(ValueError):
            project(**packet)

    def test_terminal_pause_has_no_extra_opportunity(self):
        packet = _inputs(2047, target=4.0)
        packet["rate"]["final"] = 0.25
        report = project(**packet)
        self.assertEqual(report["status"], "projected_miss")
        self.assertEqual(report["next_update"]["kind"], "phase_end")
        self.assertIsNone(report["pause_range"])
        report = project(**_inputs(2048, target=4.25))
        self.assertEqual(report["status"], "below_target_at_end")
        self.assertEqual(report["initial_save_hours"], 0)
        self.assertEqual(report["boundaries"], [])
        self.assertIsNone(report["next_update"])
        self.assertIsNone(report["next_grid"])

    def test_invalid_observation(self):
        for change in (
            dict(hours=[0.5] * 512),
            dict(hours=[1.0] * 511),
            dict(hours=_inputs(2048)["hours"] + [5.0]),
            dict(hours=_inputs(639)["hours"] + [float("inf")]),
            dict(target=1.0),
            dict(target=False),
            dict(target=float("nan")),
            dict(restart_hours=-0.1),
            dict(restart_hours=float("inf")),
            dict(exit_hours=1.1),
            dict(alarm_seen=False),
            dict(pending=True),
            dict(published=[True, 512, 640]),
            dict(published=[512]),
            dict(published=[512, 513, 513, 640]),
            dict(published=[640, 512]),
            dict(published=[512, 640, 641]),
        ):
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                project(**_inputs(640, **change))
        with self.assertRaises(ValueError):
            project(**_inputs(641, published=[512], pending=True))
        with self.assertRaises(ValueError):
            project(**_inputs(641, restart_hours=0.2))
        with self.assertRaises(ValueError):
            project(**_inputs(2048, restart_hours=0.2))
        with self.assertRaises(ValueError):
            project(**_inputs(exit_hours=1.01))

    def test_invalid_estimates(self):
        for change in (
            dict(start=1.1),
            dict(start=0.9),
            dict(preparation=1.25),
            dict(evaluation=1.0),
            dict(ordinary=0.0),
            dict(ordinary=1e308),
            dict(save=True),
            dict(final=float("nan")),
            dict(extra=1),
        ):
            packet = _inputs(640)
            packet["rate"].update(change)
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                project(**packet)
