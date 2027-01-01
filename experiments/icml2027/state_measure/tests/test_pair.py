"""Fictitious ranks, clocks, fingerprints and memory counters. No execution evidence."""

from contextlib import redirect_stdout
import copy
from io import StringIO
import json
import math
import unittest
from unittest.mock import patch

from state_measure import compare, digest, spec
from state_measure.__main__ import main

G = 2**30


def state(step, gradients=True):
    return dict(
        step=step,
        parameter_tensors=237,
        model=digest(["m", step]),
        groups=digest(["g", step]),
        moments=digest(["a", step]),
        gradients=digest(["b", step]) if gradients else None,
    )


def fixture(arm="P2", width=131072, reverse=False):
    start, prior, capacity = {
        131072: (10882, 3, 64),
        262144: (11394, 2, 32),
        524288: (11650, 1, 16),
    }[width]
    devices = [
        dict(
            rank=r,
            memory=80 * G,
            cc=[9, 0],
            uuid=digest(["uuid", r]),
            node=digest("node"),
            device="mock H100",
            torch="sim",
            cuda="sim",
            triton="sim",
            bf16_reduced=True,
            tf32=False,
        )
        for r in range(8)
    ]
    identity = dict(
        devices=devices,
        spec=spec(arm, width),
        **{
            k: digest(k)
            for k in "allocation release software recipe config checkpoint teacher_state review".split()
        },
    )
    inputs = []
    for i in range(120):
        step = start + i + 1
        tokens = 10**10 - prior * 2**30 + (i + 1) * 16 * width
        # Four sparse rows rotate through rank order. Some math rows have
        # a shorter answer or require a second projection tile.
        labels = [64] * 4 + [0] * 12
        j = (step - 1) % 5
        if j == 3:
            labels[0:2] = [48, 272]
        shift = i % 16
        labels = labels[shift:] + labels[:shift]
        work = [[digest([step, r]), [labels[r], labels[r + 8]]] for r in range(8)]
        inputs.append([step, tokens, step - i % capacity, 16 * (i % capacity), work])
    order = ["native", "state_device"]
    if reverse:
        order.reverse()
    plan = dict(
        kind="synthetic",
        order=order,
        identity=identity,
        initial=state(start, False),
        sampler=digest(inputs),
    )

    def receipt(mode, slot):
        events = []
        elapsed = 0
        for index, i in enumerate([0, 1, 0, 1] + list(range(1, 120))):
            kind = ("probe", "probe", "credit", "trace")[index] if index < 4 else "credit"
            step, tokens, packet, begin, work = inputs[i]
            seconds = 5 if i < 20 else 3 if mode == "native" else 2
            elapsed += (seconds + 1) * 10**9
            workers = []
            for rank, (pin, labels) in enumerate(work):
                ce = sum(x or width for x in labels)
                full = sum(math.ceil((x or width) / 256) for x in labels)
                empty = (2 - labels.count(0)) * (width // 4096 - 1)
                mem = dict(
                    allocated=35 * G,
                    active=38 * G,
                    reserved=45 * G,
                    current=40 * G,
                    used=42 * G,
                    busy=0.92,
                )
                members = [rank, rank + 8]
                witness = dict(
                    casts=2,
                    backward=2,
                    forward=full + empty,
                    replay=full + empty,
                    empty=empty,
                    empty_replay=empty,
                    projections=ce * 2,
                    derivatives=full,
                )
                workers.append(
                    dict(
                        rank=rank,
                        uuid=devices[rank]["uuid"],
                        inputs=pin,
                        labels=labels.copy(),
                        work=dict(
                            members=members,
                            seeds=[42 + step * 64 + k for k in members],
                            sync=[False, True],
                            teacher_positions=2 * width,
                            ce_targets=ce,
                            nonempty_tiles=full,
                            empty_tiles=empty,
                        ),
                        memory=mem,
                        candidate=None if mode == "native" else witness,
                        seconds=seconds if rank == 7 else seconds - 0.5,
                        sample=digest(["sample", step]) if i in (0, 1, 119) else None,
                    )
                )
            events.append(
                dict(
                    kind=kind,
                    step=step,
                    tokens=tokens,
                    packet=packet,
                    begin=begin,
                    width=width,
                    batch=16,
                    packed=None,
                    scores=dict(
                        denoise=2,
                        answers=1,
                        router=0,
                        state_loss=0.5,
                        objective=1.955,
                        grad=1.02,
                        background=0.1,
                    ),
                    lr=0.0003
                    * (0.55 + 0.45 * math.cos(math.pi * ((tokens - 2**25) / (10**10 - 2**25)))),
                    answer_count=sum(sum(p[1]) for p in work),
                    seconds=seconds,
                    throughput=16 * width / seconds,
                    elapsed_ns=elapsed,
                    workers=workers,
                    state=state(step) if i in (0, 1, 119) else None,
                )
            )
        now = (slot + 1) * 10**12
        fp = digest([mode, "snapshot"])
        return dict(
            plan=digest(plan),
            mode=mode,
            identity=copy.deepcopy(identity),
            loaded=[identity["checkpoint"]] * 2,
            initial=state(start, False),
            reset=state(start, False),
            teacher_after=identity["teacher_state"],
            snapshot=dict(saved=fp, loaded=fp, restored=state(start + 1, False)),
            events=events,
            start_ns=now,
            end_ns=now + elapsed,
            duration_ns=elapsed,
        )

    return [plan, receipt(order[0], 0), receipt(order[1], 1)]


def run(records):
    return compare(*records, pins=list(map(digest, records)))


class Comparison(unittest.TestCase):
    def test_snapshot_bytes_are_role_specific(self):
        for reverse in (False, True):
            for target in (0, 1):
                for reuse_parent in (True, False):
                    plan, *records = fixture(reverse=reverse)
                    duplicate = (
                        plan["identity"]["checkpoint"]
                        if reuse_parent
                        else records[1 - target]["snapshot"]["saved"]
                    )
                    records[target]["snapshot"].update(saved=duplicate, loaded=duplicate)
                    with self.assertRaisesRegex(ValueError, "checkpoint|snapshot"):
                        run([plan, *records])  # Recompute all external pins for the mutation.

    def test_paired_accounting(self):
        for arm, n in (("P1", 131072), ("P2", 262144), ("D1", 524288), ("D2", 131072)):
            with self.subTest(arm=arm):
                records = fixture(arm, n, arm.startswith("D"))
                result = run(records)
                self.assertTrue(result["observed_exact"])
                self.assertFalse(result["approved"])
                self.assertEqual(result["positions_per_second_ratio"], 1.5)
                self.assertEqual(result["paired_block_interval95"], [1.5, 1.5])
                work = result["work_per_mode"]
                self.assertEqual(work["timed"]["positions"], 1600 * n)
                self.assertEqual(work["credited"]["positions"], 1920 * n)
                self.assertEqual(work["discarded"]["positions"], 48 * n)
                self.assertEqual(
                    work["timed"]["ce_targets"], 1200 * n + 100 * 256 + 20 * (48 + 272 - 128)
                )
                self.assertEqual(work["timed"]["nonempty_tiles"], 1200 * n // 256 + 420)
                self.assertEqual(work["timed"]["empty_tiles"], 400 * (n // 4096 - 1))
                self.assertEqual(result["native"]["timed_window_seconds"], 400)
                self.assertEqual(result["native"]["timed_update_seconds"], 300)
                self.assertEqual(
                    result["state_device"]["ce_targets_per_second"],
                    work["timed"]["ce_targets"] / 200,
                )
                for value in (
                    records[0]["identity"]["devices"][0]["uuid"],
                    records[0]["sampler"],
                    "workers",
                ):
                    self.assertNotIn(value, json.dumps(result))

    def test_drift_and_memory(self):
        records = fixture()
        events = records[-1]["events"]
        events[0]["workers"][1]["sample"] = digest("probe mismatch")
        events[3]["state"]["gradients"] = digest("changed clip")
        events[-1]["state"]["moments"] = digest("changed optimizer")
        events[-1]["scores"]["grad"] += 0.1
        events[-1]["workers"][1]["memory"]["busy"] = None
        events[0]["workers"][1]["memory"].update(active=65 * G, reserved=75 * G, used=43 * G)
        result = run(records)
        self.assertFalse(result["observed_exact"])
        side = result["state_device"]
        self.assertEqual(side["restart"]["mismatches"]["rank_samples"], 1)
        self.assertEqual(side["trace_replay"]["mismatches"]["gradients"], 1)
        self.assertEqual(result["cross_mode"]["mismatches"]["moments"], 1)
        self.assertGreater(result["cross_mode"]["max_scalar_tolerance_fraction"], 1)
        self.assertFalse(side["below_memory_limits"])
        self.assertEqual(side["memory_all_updates"]["minimum_headroom_bytes"], 2 * G)
        self.assertEqual(side["memory_timed"]["minimum_headroom_bytes"], 33 * G)
        self.assertEqual(side["memory_timed"]["busy_rank_samples"], 799)
        self.assertIsNone(side["memory_timed"]["mean_busy_fraction"])

    def test_same_bad_settings_on_both_workers(self):
        for change in ("teacher", "width", "arm", "rank", "device", "claim"):
            with self.subTest(change=change):
                plan, left, right = fixture()
                identity = plan["identity"]
                if change == "rank":
                    identity["devices"][0]["rank"] = 1
                elif change == "device":
                    identity["devices"][0]["cc"] = [8, 0]
                elif change == "claim":
                    plan["kind"] = "worker"
                else:
                    identity["spec"][change] = {
                        "teacher": digest("wrong"),
                        "width": 65536,
                        "arm": "H2",
                    }[change]
                for record in (left, right):
                    record.update(identity=identity, plan=digest(plan))
                with self.assertRaises(ValueError):
                    run((plan, left, right))

    def test_ratio_of_sums(self):
        records = fixture()
        # Equal targets. Half the measured candidate window takes one second
        # and half takes two. Arithmetic mean of instantaneous ratios is 2.25.
        for row in records[-1]["events"][-50:]:
            row["seconds"] = 1
            row["throughput"] *= 2
            for w in row["workers"]:
                w["seconds"] = 1
        result = run(records)
        self.assertEqual(result["positions_per_second_ratio"], 2.0)
        self.assertEqual(result["window_rate_ratio"], 4 / 3)
        lo, hi = result["paired_block_interval95"]
        self.assertLess(lo, 2.0)
        self.assertGreater(hi, 2.0)
        self.assertLessEqual(hi, 3.0)

    def test_cli(self):
        records = fixture()
        args = [
            "audit",
            "--plan",
            "p",
            "--first",
            "a",
            "--second",
            "b",
            "--pins",
            *map(digest, records),
        ]
        serialized = [json.dumps(obj).encode() for obj in records]
        output = StringIO()
        with (
            patch("sys.argv", args),
            patch("pathlib.Path.read_bytes", side_effect=serialized),
            redirect_stdout(output),
        ):
            main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["kind"], "synthetic")
        self.assertFalse(result["approved"])
        with (
            patch("sys.argv", args),
            patch("pathlib.Path.read_bytes", return_value=b'{"x":0,"x":0}'),
            self.assertRaisesRegex(ValueError, "duplicate"),
        ):
            main()

    def test_reject(self):
        records = fixture()
        plan, first, second = records
        row = second["events"][-1]
        w = row["workers"][0]
        wrong = digest("other")
        for record, key, bad in (
            (second, "events", second["events"][:-1]),
            (second, "start_ns", first["start_ns"]),
            (second, "teacher_after", wrong),
            (second, "loaded", [wrong] * 2),
            (row, "packed", [12, 1024, 65]),
            (second["identity"]["devices"][1], "uuid", w["uuid"]),
            (second["initial"], "groups", wrong),
            (second["reset"], "moments", wrong),
            (second["snapshot"]["restored"], "model", wrong),
            (second["snapshot"], "loaded", wrong),
            (row, "step", row["step"] - 1),
            (row, "begin", 0),
            (row, "answer_count", row["answer_count"] + 1),
            (row, "seconds", 1.5),
            (row, "elapsed_ns", row["elapsed_ns"] - 2 * 10**9),
            (row, "throughput", row["throughput"] * 8),
            (row, "workers", row["workers"][:-1]),
            (row["scores"], "objective", 1.95),
            (row["scores"], "background", float("nan")),
            (w, "rank", False),
            (w, "inputs", wrong),
            (w, "labels", [0, 352]),
            (w, "sample", None),
            (w["work"], "sync", [True, True]),
            (w["work"], "teacher_positions", 0),
            (w["candidate"], "derivatives", 0),
            (w["memory"], "active", 0),
            (second["events"][0]["workers"][2], "inputs", wrong),
        ):
            with self.subTest(key=key):
                old, record[key] = record[key], bad
                with self.assertRaises(ValueError):
                    run(records)
                record[key] = old
        with self.assertRaises(ValueError):
            compare(plan, first, second, pins=[wrong] * 3)
        for width in (65536, 131072.0, 288):
            with self.assertRaises(ValueError):
                spec("P1", width)
