"""No model, distributed process or tensor import during discovery."""

from copy import deepcopy
import json
from pathlib import Path
import signal
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from outer_ddp import __main__ as launcher
from outer_ddp import compare, source_digest, visits


def trial(nested=True):
    cuts = list(range(0, 288, 64))
    groups = cuts[::2]
    return SimpleNamespace(
        forward=cuts, registered=cuts, groups=groups, backward=cuts[::-1], _inside=False,
        group_replay=groups[::-1] if nested else [], rebuilt=cuts if nested else [],
        nested=[128, 0] if nested else [],
    )


class Checks(unittest.TestCase):
    def test_partial_group_and_early_stop(self):
        control = trial()
        trace = visits(288, control, "nested")
        self.assertEqual(trace["counts"]["nested_entries"], 2)
        self.assertEqual(trace["counts"]["rebuilt_segment_requests"], 5)
        original = visits(288, (control.forward, control.backward + control.nested), "original")
        self.assertEqual(trace["offsets"], original["offsets"])
        self.assertEqual(visits(288, trial(False), "bypass")["counts"]["backward_entries"], 5)

    def test_incomplete_or_unexpected_replay(self):
        for field, bad in (("nested", [128]), ("nested", [128, 0, 0]),
                           ("rebuilt", [128, 0]), ("group_replay", [128, 0]),
                           ("backward", [128]), ("_inside", True)):
            trace = trial()
            setattr(trace, field, bad)
            with self.subTest(field=field), self.assertRaises(ValueError):
                visits(288, trace, "nested")
        with self.assertRaises(ValueError):
            visits(288, trial(), "bypass")

    def test_row_and_update_mismatch(self):
        sample = dict(lease=dict(forward=5, replay=9, casts=1), visits=visits(288, trial(), "nested"))
        pair = [dict(values=dict(pre_clip="same"), rows=[deepcopy(sample) for _ in range(4)])
                for _ in range(2)]
        self.assertEqual(compare(pair, pair, "nested")["ce_casts"], 8)
        for field in ("offsets", "pre_clip", "lease", "rows"):
            bad = deepcopy(pair)
            if field == "offsets":
                bad[1]["rows"][2]["visits"]["offsets"].pop()
            elif field == "pre_clip":
                bad[1]["values"]["pre_clip"] = "changed"
            elif field == "lease":
                bad[1]["rows"][0]["lease"]["replay"] += 1
            else:
                bad[0]["rows"].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(pair, bad, "nested")

    def test_anon_limit_prevents_launch(self):
        with patch.object(launcher, "anonymous", return_value=11_900_000_000), \
                patch("sys.argv", ["outer_ddp"]), patch("subprocess.Popen") as spawn:
            with self.assertRaisesRegex(ValueError, "starting headroom"):
                launcher.run()
            spawn.assert_not_called()

    def test_anon_cap_stops_only_live_worker_group(self):
        done, live = Mock(pid=987654321), Mock(pid=987654322)
        done.poll.return_value = 0
        live.poll.return_value = None
        with patch.object(launcher, "anonymous", side_effect=[100, 14_600_000_000]), \
                patch("sys.argv", ["outer_ddp"]), patch("os.killpg") as kill, \
                patch("subprocess.Popen", side_effect=[done, live]) as spawn:
            with self.assertRaisesRegex(ValueError, "anon cap"):
                launcher.run()
            kill.assert_called_once_with(live.pid, signal.SIGTERM)
            self.assertTrue(all(c.kwargs["start_new_session"] for c in spawn.call_args_list))
            done.wait.assert_called_once()
            live.wait.assert_called_once()

    def test_evidence(self):
        evidence = json.loads((Path(__file__).resolve().parents[1] / "evidence.json").read_text())
        self.assertEqual(evidence["source_sha256"], source_digest())
        self.assertEqual((evidence["backend"], evidence["ranks"]), ("gloo", 2))
        modes = evidence["modes"]
        self.assertEqual(modes["both"]["updates"], modes["cast"]["updates"])
        for mode in modes.values():
            self.assertEqual(mode["matched_restarts"], 3)
            counts = mode["counts"]
            for treatment, observed in counts.items():
                self.assertEqual(observed["forward_entries"], 36)
                self.assertEqual(observed["ce_casts"], 8)
                self.assertEqual(observed["backward_entries"], 36 if treatment == "bypass" else 52)
            self.assertEqual(counts["nested"]["replayed_groups"], 20)
            self.assertEqual(counts["bypass"]["replayed_groups"], 0)
            for step, update in enumerate(mode["updates"], 1):
                self.assertEqual(update["post"]["step"], step)
                self.assertLess(update["norm"], 1)
                self.assertEqual(update["pre_clip"], update["post"]["gradients"])
