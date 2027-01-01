"""The first generated invoice must close before a separate timing request."""

from unittest import TestCase

from generated_device import allocation as numeric
from generated_device.tests import test_allocation as fixture
from qr7_capacity import BEGIN, END
from sustained_protocol import allocation


class TestPhase(TestCase):
    def setUp(self):
        original = fixture.PostTraining()
        original.setUp()
        self.info = original.raw
        self.rows = self.info["states"]
        self.args = dict(original.params, prior="arithmetic")
        self.rows[numeric.SLOT] = dict(id="arithmetic", status="job_succeeded", hours=3.9)

    def read(self):
        return allocation.scope(self.info, **self.args)

    def test_counts(self):
        self.assertEqual(self.read()["with_proposal"], 40)
        self.args["now"] = END
        with self.assertRaises(ValueError):
            self.read()
        self.args.update(now=BEGIN, diagnostic="profile")
        self.rows[allocation.SLOT] = dict(id="profile", status="job_queuing", hours=0)
        self.info.update(committed=48, research_committed=40)
        row = self.read()
        self.assertEqual((row["original"], row["qr7"], row["service"]), (8, 32, 48))
        self.args["diagnostic"] = None
        with self.assertRaises(ValueError):
            self.read()

    def test_prior_required(self):
        data = self.rows
        valid = data.pop(numeric.SLOT)
        with self.assertRaises(ValueError):
            self.read()
        for patch in (dict(status="job_running"), dict(status="job_failed"), dict(id="wrong"),
                      dict(hours=0), dict(hours=True), dict(hours=4.2), dict(hours=float("nan"))):
            data[numeric.SLOT] = dict(valid, **patch)
            with self.assertRaises(ValueError):
                self.read()
        data[numeric.SLOT] = valid
        for key in (numeric.RID, allocation.RID):
            data[key + "/002"] = dict(valid, id="other")
            with self.assertRaises(ValueError):
                self.read()
            del data[key + "/002"]
