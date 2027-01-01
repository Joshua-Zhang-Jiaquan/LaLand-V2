"""Compare public reader events with zero, partial and complete QR7 settlement."""

from copy import deepcopy
from math import fsum
from unittest import TestCase

import qr7_account as qr7
from restart_audit import digest
from stage_outlook import CASES_USED, scenario
from stage_outlook.public import public


def closures(n):
    # Invented starts consistent with the public observations, exactly one hour apiece.
    rows = []
    for i, delay in enumerate([0, 1, 3, 2][:n]):
        start = qr7.utc("2027-01-01T01:28:21Z") + delay * 1000
        rows.append(
            dict(
                slot=i + 1,
                evidence=digest(["synthetic", i]),
                status="job_stopped",
                start_ms=start,
                finish_ms=start + qr7.HOUR,
                billed_ms=qr7.HOUR,
            )
        )
    return dict(anchor=qr7.ANCHOR, observed_utc="2027-01-01T03:00:00Z", closed=rows)


class Transfer(TestCase):
    def test_fixed_exposure(self):
        original = deepcopy(public())
        original.pop("qr7")
        original["held"]["transfer"] = 0
        baseline = {name: scenario(original, name) for name in CASES_USED}
        cuts = set()
        for n in (0, 2, 4):
            raw = closures(n)
            snap = public(raw, pin=digest(raw)) if n else public()
            cuts.add(snap["digest"])
            hold = (4 - n) * 8 * 2870 / 60
            charge = n * 8
            self.assertEqual(snap["qr7"]["open_qr7_cards"], (4 - n) * 8)
            self.assertAlmostEqual(snap["charged"]["transfer"], charge)
            self.assertAlmostEqual(snap["held"]["transfer"], hold)
            for name, ref in baseline.items():
                with self.subTest(closures=n, case=name):
                    out = scenario(snap, name)
                    for key in ("minimum_phase_rate", "conditional_room", "conditional_clock"):
                        self.assertEqual(out[key], ref[key])
                    self.assertEqual(set(out["conditional_room"]), {"finalist", "reserve"})
                    c = out["conditional_campaign"]
                    self.assertAlmostEqual(c["booked"], hold)
                    self.assertAlmostEqual(
                        c["charged"], ref["conditional_campaign"]["charged"] + charge
                    )
                    self.assertAlmostEqual(c["exposure"], c["charged"] + hold)
                    self.assertAlmostEqual(c["room"], 7500 - c["exposure"])
                    for order in ("independent", "barrier"):
                        current, prior = out[order], ref[order]
                        for k in ("status", "elapsed_min", "latest_window_min", "mean_cards"):
                            self.assertEqual(current[k], prior[k])
                        peak = fsum(snap["charged"].values()) + fsum(snap["held"].values())
                        for a, b in zip(current["events"], prior["events"], strict=True):
                            self.assertEqual(
                                {k: v for k, v in a.items() if not k.startswith("campaign_")},
                                {k: v for k, v in b.items() if not k.startswith("campaign_")},
                            )
                            self.assertAlmostEqual(
                                a["campaign_charged"], b["campaign_charged"] + charge
                            )
                            self.assertAlmostEqual(
                                a["campaign_booked"], b["campaign_booked"] + hold
                            )
                            self.assertAlmostEqual(
                                a["campaign_room"], b["campaign_room"] - hold - charge
                            )
                            self.assertLessEqual(a["cards"], 32)
                            peak = max(peak, 7500 - a["campaign_room"])
                        self.assertAlmostEqual(current["peak_campaign"], peak)
                        self.assertAlmostEqual(
                            current["peak_campaign"], prior["peak_campaign"] + hold + charge
                        )
                        if current["status"] == "complete" and current["events"]:
                            last = current["events"][-1]
                            for key in ("charged", "booked", "room"):
                                self.assertAlmostEqual(c[key], last["campaign_" + key])
        self.assertEqual(len(cuts), 3)

    def test_unverified_terminal_rejected(self):
        with self.assertRaisesRegex(ValueError, "terminal export"):
            public(closures(1), pin=digest(closures(2)))
