"""Public aggregate and in-memory synthetic regressions only."""

import copy
import json
import unittest
from unittest.mock import patch

from shortlist_audit import PUBLIC, _panel, _timing, audit, order, records, verify
from clock_fit import reports

PANEL = PUBLIC / "qualification/clocks-dec30-30.json"
PANEL_PIN = "ad255bd077748f07c8c23b626a37d68dd11d009c410b356fe4531ad0ff74eb97"
FIT = PUBLIC / "qualification/clock-fit-dec30-30.json"
FIT_PIN = "53a7025ae152e56c255c5828bf38c8fff1923330ce2727452e85d101b7dd15e7"


def source(number):
    return reports.load(PUBLIC / "screens" / (records.NAMES[number - 7] + ".json"))[0]


def synthetic():
    # Generate 32 timing vectors from scratch, including a teacher preparation example.
    items, data = {}, {}
    for i, name in enumerate(records.NAMES, 7):
        prep = 0.4 if i in (23, 24) else 0.0
        items[name] = dict(exit_hours=1.8, prep=prep)
        data[name] = dict(
            trainer_exit_hours=1.8,
            teacher_hours=prep,
            components=dict(ordinary=0.003, evaluation=0.02, save=0.01, final=0.08),
            train_positions_per_second=380000,
            profile_positions_per_second=391000,
        )
    return items, data, dict(loop=records.NAMES[16:18], single=records.NAMES[30:32])


class Public(unittest.TestCase):
    def test_frozen_rehearsal_stays_pending(self):
        # Limit this fixture to the original public subset even after S37/S38 appear.
        items, data = records.components(PUBLIC / "screens", _panel(PANEL, PANEL_PIN))
        subset = tuple({n: m[n] for n in records.NAMES[:30]} for m in (items, data))
        with patch.object(records, "components", return_value=subset):
            result = audit(PANEL, PANEL_PIN, fit=FIT, fit_sha256=FIT_PIN)
        self.assertEqual(len(result["objectives"]["reports"]), 6)
        self.assertEqual(result["reviewed_components"], 30)
        self.assertEqual(result["qualified"], 30)
        self.assertEqual(result["missing_reports"], list(records.NAMES[30:]))
        self.assertEqual(len(result["missing_clocks"]), 6)
        self.assertEqual(
            result["development_picks"],
            dict(
                loop=["s30-flat-ar-loop-s42", "s28-flat-loop-s42"],
                single=["s35-window-s42", "s27-flat-s42"],
            ),
        )
        self.assertFalse(
            any(result[k] for k in ("scheduler_authenticated", "selection_ready", "matched_cost"))
        )
        self.assertEqual(result["status"], "incomplete_rehearsal")
        self.assertEqual(result["timing"], dict(status="pending", projection=None))

    def test_pins_and_panel_corruption(self):
        with self.assertRaises(ValueError):
            _panel(PANEL, "0" * 64)
        panel, _ = reports.load(PANEL)
        panel["median_wall_seconds"]["ar"]["ordinary"] *= 2
        with patch.object(reports, "load", return_value=(panel, PANEL_PIN)):
            with self.assertRaisesRegex(ValueError, "medians"):
                _panel(PANEL, PANEL_PIN)
        anchors = _panel(PANEL, PANEL_PIN)
        anchors[records.NAMES[0]]["report"] = "0" * 64
        with self.assertRaises(ValueError):
            records.components(PUBLIC / "screens", anchors)

    def test_summary_mutation(self):
        source = dict(selection_ready=False)
        pin = records.sha(records.encode(source) + b"\n")
        with patch.object(reports, "load", return_value=(source, pin)):
            verify(source, "unused", pin)
            with self.assertRaises(ValueError):
                verify(dict(selection_ready=True), "unused", pin)

    def test_fit_mutation_even_when_repinned(self):
        forecasts, _ = reports.load(FIT, FIT_PIN)
        saved = copy.deepcopy(forecasts)
        saved["scenarios"]["nominal"]["arms"]["s35-window-s42"]["grid"]["step"] += 1
        picks = dict(
            loop=["s30-flat-ar-loop-s42", "s28-flat-loop-s42"],
            single=["s35-window-s42", "s27-flat-s42"],
        )
        pin = records.digest(saved)
        with patch.object(reports, "load", return_value=(saved, pin)):
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                _timing({}, forecasts["reports"], picks, [], PANEL_PIN, FIT, pin)

    def test_ineligible_replay_and_s16(self):
        item = source(16)
        self.assertTrue(records.qualification(item)["qualified"])
        item["profiles"][0]["cost"]["mass_audit"] = None
        with self.assertRaises(ValueError):
            records.qualification(item)
        item = source(7)
        profile = item["profiles"][0]
        profile["profile"]["peak_board_fraction"] = 0.968
        self.assertFalse(records.qualification(item)["qualified"])
        profile["profile"]["peak_board_fraction"] = 0.93
        profile["cost"]["mass_audit"]["flagged"] = 1
        self.assertFalse(records.qualification(item)["qualified"])
        profile["replay"]["checks"].pop()
        with self.assertRaises(ValueError):
            records.qualification(item)

    def test_scoring_corruption(self):
        original = source(35)
        for mutate in (
            lambda d: d.update(oracle=True),
            lambda d: d["linked"].update(oracle=True),
            lambda d: d["linked"]["overall"].update(tokens=2000),
            lambda d: d["domains"]["english"].update(net=22),
            lambda d: d["domains"]["chinese"]["long"].update(nll=0.2),
            lambda d: d.update(span=4096),
        ):
            item = copy.deepcopy(original)
            mutate(item["intervals"][-1]["development"])
            with self.assertRaises(ValueError):
                records.scores(item)

    def test_future_control_specs(self):
        for number, family, keep in ((37, "sparse", 10), (38, "hybrid", 8)):
            row = source(36)
            name = records.NAMES[number - 7]
            recipe = row["recipe"]
            recipe["id"] = row["receipt"]["id"] = name
            recipe["architecture"]["family"] = family
            recipe["policy"][0] = keep
            settings = {k: v for k, v in recipe.items() if k not in ("stream", "teacher_sha256")}
            spec = dict(
                id=name, kind="train", phase="screen", minutes=75, config=dict(settings, steps=512)
            )
            row["receipt"]["spec"] = records.sha(
                (json.dumps(spec, sort_keys=True, indent=2) + "\n").encode()
            )
            records.recipe_check(row, number)
            recipe["architecture"]["family"] = "linear"
            with self.assertRaises(ValueError):
                records.recipe_check(row, number)


class Logic(unittest.TestCase):
    def test_ties_and_nonqualified_rows(self):
        common = dict(qualified=True, rounds=2, nll=3, linked_nll=2, rate=20, net_count=1)
        rows = dict(
            h=common,
            j=common,
            d=dict(common, nll=2, qualified=False),
            k=dict(common, net_count=2, nll=4),
            i=dict(common, net_count=2, nll=4, linked_nll=1),
            y=dict(common, rate=22),
            x=dict(common, rate=22),
            p=dict(common, rounds=1),
        )
        paths, picks = order(rows)
        self.assertEqual(paths["loop"], ["x", "y", "h", "j", "i", "k"])
        self.assertEqual(picks, dict(loop=["x", "i"], single=["p"]))
        for key, value in (
            ("rate", float("nan")),
            ("qualified", 1),
            ("rounds", True),
            ("net_count", 41),
        ):
            with self.assertRaises(ValueError):
                order(dict(rows, bad=dict(common, **{key: value})))

    def test_complete_and_missing_clock(self):
        items, data, picks = synthetic()

        def timing(missing):
            return _timing(items, data, picks, missing, PANEL_PIN, None, None)

        self.assertEqual(timing([records.NAMES[0]])["status"], "pending")
        result = timing([])
        projection = result["projection"]
        self.assertEqual(result["status"], "projected_window")
        self.assertTrue(projection["estimate_only"])
        self.assertEqual(len(projection["projections"]), 4)
        for name in picks["loop"]:
            self.assertEqual(projection["rates"][name]["start"], 2.2)
        self.assertAlmostEqual(projection["upper_hours"], projection["target_hours"] * 1.02)

    def test_empty_common_horizon(self):
        items, data, picks = synthetic()
        data[picks["single"][0]]["trainer_exit_hours"] = 20.0
        items[picks["single"][0]]["exit_hours"] = 20.0
        result = _timing(items, data, picks, [], PANEL_PIN, None, None)
        self.assertEqual(result, dict(status="no_common_window", projection=None))


if __name__ == "__main__":
    unittest.main()
