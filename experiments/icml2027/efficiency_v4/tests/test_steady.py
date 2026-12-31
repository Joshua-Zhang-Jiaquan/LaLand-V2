from unittest import TestCase

from efficiency_v4.steady import summarize


def fixture():
    rows = [
        dict(
            step=1 + i,
            stage=0,
            width=16384,
            batch=32,
            seconds=2.0,
            mean_board_fraction=0.9,
        )
        for i in range(128)
    ]
    rows[-1].update(dev=4.1, width=15936, batch=16)
    return rows, {r["step"]: 1000 + r["step"] * 3 for r in rows}


class Steady(TestCase):
    def test_counts_include_truncated_last_update_exclude_development_telemetry(self):
        rows, times = fixture()
        summary, w = summarize(rows, times)
        self.assertEqual(len(w), 127)
        self.assertEqual(w[-1], (1379, 1381))
        self.assertEqual(summary["positions"], 127 * 524288 + 15936 * 16)
        self.assertEqual(summary["positions_per_second"], summary["positions"] / 256)
        self.assertEqual(summary["hours"], 8 * 256 / 3600)

    def test_refuse_missing_and_overlapping_steps(self):
        for mutation in ("absent", "skip", "overlap", "stage"):
            r, e = fixture()
            if mutation == "absent":
                e.pop(33)
            elif mutation == "skip":
                r[63]["step"] = 0
            elif mutation == "stage":
                r[-1]["stage"] = 1
            else:
                e[40] -= 1.5
            with self.assertRaises(ValueError):
                summarize(r, e)
