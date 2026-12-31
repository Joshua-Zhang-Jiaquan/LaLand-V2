from hashlib import sha256
import unittest
from unittest.mock import patch

from restart_audit import admission as a


def projection():
    cost = {k: 0 for k in a.HOURS}
    cost["screen"] = 422
    before = dict(
        event="reviewed",
        review=a.REVIEW,
        committed=0,
        reserved_hours=256,
        charged_and_reserved=cost,
        steps=10882,
    )
    rows = [
        dict(arm=k, before=i * 8, status="job_queuing", event="submitted")
        for i, k in enumerate(a.ARMS)
    ]
    return dict(
        preview=[before],
        dispatch=[before, *rows],
        observed=6,
        jobs={
            k: dict(
                job_id=k,
                status="job_queuing",
                device="NVIDIA_H100_SXM_80G",
                roles=1,
                instances=1,
                gpu_count=8,
                priority_name="4",
                project_id="sample",
                max_running_time_ms=28_800_000,
            )
            for k in a.ARMS
        },
        allocation=[dict(id=k, status="job_queuing", cards=8) for k in a.ARMS],
        events=[
            dict(
                object_id=k,
                object_type="job",
                reason="Unschedulable",
                first_timestamp="1000",
                last_timestamp="2000",
                message="Insufficient cpu",
            )
            for k in a.ARMS
        ],
    )


class TestReview(unittest.TestCase):
    def test_cap_queue_and_dispatch_order(self):
        self.assertEqual(a.accounting(projection())["campaign_after_reservation"], 678)
        for change in (
            lambda x: x["dispatch"].pop(),
            lambda x: x["dispatch"][4].update(before=16),
            lambda x: x["preview"][0].update(committed=1),
            lambda x: x["preview"][0]["charged_and_reserved"].update(screen=645),
        ):
            v = projection()
            change(v)
            with self.assertRaises(ValueError):
                a.accounting(v)

    @patch.object(a, "PROJECT", sha256(b"sample").hexdigest())
    def test_all_eight_card_requests_count_while_queued(self):
        self.assertEqual(a.inventory(projection())["cards"], 32)
        for defect in (
            dict(gpu_count=1),
            dict(project_id="other"),
            dict(priority_name=3),
            dict(device="unknown"),
            dict(max_running_time_ms=28_800_001),
            dict(job_id="H2"),
            dict(status="job_running"),
        ):
            v = projection()
            v["jobs"]["F1"].update(defect)
            with self.assertRaises(ValueError):
                a.inventory(v)

    @patch.object(a, "PROJECT", sha256(b"sample").hexdigest())
    def test_partial_inventory_or_wrong_event(self):
        for change in (
            lambda x: x["allocation"].pop(),
            lambda x: x["allocation"].append(x["allocation"][0]),
            lambda x: x["events"].pop(),
            lambda x: x["events"][0].update(message="different reason"),
            lambda x: x["events"][0].update(last_timestamp=9999),
        ):
            v = projection()
            change(v)
            with self.assertRaises(ValueError):
                a.inventory(v)
