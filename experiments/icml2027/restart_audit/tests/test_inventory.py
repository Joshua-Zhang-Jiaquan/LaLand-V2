from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest import TestCase

from restart_audit.inventory import describe


class Inventory(TestCase):
    def setUp(self):
        self.name = "checked-10240.json"
        payload = (Path(__file__).resolve().parents[1] / self.name).read_bytes()
        self.pin = hashlib.sha256(payload).hexdigest()
        self.x = json.loads(payload)

    def test_historical(self):
        text = describe(self.x, self.name, self.pin)
        self.assertIn("13 checkpoint records", text)
        self.assertIn("1,664 updates", text)
        self.assertIn("52.4883 saved optimizer H100-hours", text)
        self.assertIn("10,240 | +0.01309", text)
        self.assertIn("through 10240 10240 10240 9856", text)
        self.assertIn(self.pin, text)

    def test_rejects_gaps_overcount_and_wrong_clocks(self):
        for op in (
            lambda d: d["readers"]["F2"].pop(0),
            lambda d: d["readers"]["F1"].reverse(),
            lambda d: d["pairs"].pop("9856"),
            lambda d: d.update(optimizer_hours_saved=98.5611),
            lambda d: d["readers"]["H2"][0].update(seconds=100.0),
            lambda d: d["readers"]["H1"][0]["receipt"].update(positions=1),
            lambda d: d.update(split="other"),
        ):
            src = deepcopy(self.x)
            op(src)
            with self.assertRaises(ValueError):
                describe(src, self.name, self.pin)
