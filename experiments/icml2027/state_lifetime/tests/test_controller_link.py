"""Replay the real controller and receipt audit using toy parameters and fake clocks."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import state_lifetime as lifetime
from state_lifetime.tests.test_lifetime import generated
from state_measure import digest
from state_controller.tests.test_controller import Generated
from state_receipts import compare


def synthetic(plan, first, second, **kwargs):
    if plan["kind"] != "synthetic":
        raise ValueError("generated test only")
    return compare(plan, first, second, **kwargs)["summary"]


class ControllerLink(TestCase):
    @classmethod
    def setUpClass(cls):
        rows, proofs = [], []
        for i in range(2):
            t = Generated(131072, i)
            body, proof = t.run()
            body.update(
                {k: t.template[k] for k in ("start_ns", "end_ns", "duration_ns")}
            )
            rows.append(body)
            proofs.append(proof)
        cls.case, cls.inputs = generated((t.plan, rows, proofs))

    def test_generated_receipts(self):
        with self.assertRaisesRegex(ValueError, "worker evidence"):
            lifetime.verify(*self.case, **self.inputs)
        # This test adapter admits synthetic fixtures only. Keep the actual
        # state_receipts.compare, the peak audit and the cost path intact.
        with patch.object(lifetime, "_receipts", synthetic):
            result = lifetime.verify(*self.case, **self.inputs)
        self.assertFalse(result["approved"])
        self.assertTrue(result["observed_exact"])
        self.assertEqual(result["width"], 131072)

    def test_reject_unrelated_parent(self):
        wrong = deepcopy(self.inputs)
        wrong["pins"]["parent_meta"] = digest("other simulated parent")
        with (
            patch.object(lifetime, "_receipts", synthetic),
            self.assertRaisesRegex(ValueError, "misbound worker receipt"),
        ):
            lifetime.verify(*self.case, **wrong)
