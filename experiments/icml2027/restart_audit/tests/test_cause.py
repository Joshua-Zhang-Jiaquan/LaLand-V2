from copy import deepcopy
import unittest

from restart_audit.cause import ARMS, MESSAGE, verify


def fixture():
    jobs, events = [], []
    for arm in ARMS:
        jobs.append(
            dict(
                job_id=arm,
                project_id="a",
                name=f"laland-v2-ic27-iterative-v4-{arm.lower()}-s42-004",
                status="job_stopped",
                running_time_ms=450000,
                max_running_time_ms=500000,
                gpu_count=8,
                priority_name="4",
                created_at=0,
                finished_at=460000,
                timeline=dict(created=0, run=10000, finished=460000),
            )
        )
        events.append(
            dict(
                object_id=arm,
                object_type="job",
                reason="JobStopping",
                message=MESSAGE,
                first_timestamp=454000,
                last_timestamp=454000,
            )
        )
    return (
        dict(
            time="1970-01-01T00:08:00+00:00",
            events=events,
            total=8,
            count=8,
            public="a",
            alternative="b",
            balances={
                "a": dict(member_remain_budget="-1.1", remain_budget="99"),
                "b": dict(member_remain_budget="1", remain_budget="1"),
            },
        ),
        jobs,
    )


class Events(unittest.TestCase):
    def test_member_and_project_budgets_are_separate(self):
        a, jobs = fixture()
        out = verify(a, jobs)
        self.assertTrue(out["original_member_negative"])
        self.assertTrue(out["original_project_positive"])
        self.assertEqual(out["terminal_delay_seconds"], 6)
        a["balances"]["a"]["member_remain_budget"] = "0"
        self.assertFalse(verify(a, jobs)["original_member_negative"])
        a["balances"]["a"]["member_remain_budget"] = "NaN"
        with self.assertRaises(ValueError):
            verify(a, jobs)

    def test_all_events_must_match(self):
        a, jobs = fixture()
        for k, v in (
            ("object_id", "F2"),
            ("object_type", "instance"),
            ("reason", "Killing"),
            ("message", "unrelated"),
            ("first_timestamp", 460001),
        ):
            b = deepcopy(a)
            b["events"][0][k] = v
            with self.assertRaises(ValueError):
                verify(b, jobs)
        for k, v in (
            ("count", 7),
            ("alternative", "a"),
            ("time", "1970-01-01T03:10:00+00:00"),
        ):
            with self.assertRaises(ValueError):
                verify({**a, k: v}, jobs)
