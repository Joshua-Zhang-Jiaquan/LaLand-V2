"""Generated clocks and eight-card monitors for every successive training width."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from activity_phase import audit
import boundary_snapshot as b
import width_activity as w


def save(p, x):
    raw = json.dumps(x, sort_keys=True).encode()
    p.write_bytes(raw)
    return sha256(raw).hexdigest()


def sensor(t, i, busy=60, mib=8192):
    stamp = datetime.fromtimestamp(t, timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")
    return f"{stamp},{i},{busy},{mib},81920,{200+i*10}\n"


def generated(root, stage):
    """No model, tasks or real logs. Warmup and evaluation are conspicuous."""
    first, stop = stage.start, stage.start + 119
    arm = "F2"
    rid = "iterative-v4-f2-s42"
    out, ledger = root / "results" / rid, root / "ledger" / rid
    (ledger / "001").mkdir(parents=True)
    out.mkdir(parents=True)
    sidecars = dict(replay="a" * 64, development="b" * 64)
    rows, events, monitor = {}, {}, []
    with (out / "training.jsonl").open("wb") as training:
        training.write(b"{}\n" * (first - 1))
        seal = sha256()
        for i in range(first, stop + 1):
            hours = i / 45
            end = 1700000000 + i * 10
            busy = 0.9 if first + 20 <= i < stop else 0.1
            row = dict(
                step=i,
                width=stage.width,
                stage=w.STAGES.index(stage),
                tokens=b.positions(i),
                batch=16,
                seconds=8,
                hours=hours,
                grad=0.1,
                objective=1.3,
                throughput=2 * stage.width,
                mean_gpu_busy=busy,
                peak_board_fraction=0.2,
                mean_board_fraction=0.15,
                board_gib=16,
                reserved_gib=12,
            )
            if i == stop:
                row.update(dev=4.1, dev_metric="causal")
            rows[i] = row
            raw = json.dumps(row).encode() + b"\n"
            training.write(raw)
            seal.update(raw)
            events[i] = dict(step=i, event="update", epoch=end, attempt="hidden", hours=hours)
            for lag in (7, 5, 3, 1):
                for card in range(8):
                    monitor.append(
                        sensor(
                            end - lag + 0.001 * card,
                            card,
                            30 + card if busy > 0.8 else 99,
                            8192 + 256 * card,
                        )
                    )
    (out / "cost.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events.values()))
    (ledger / "001" / "gpu.csv").write_text("".join(monitor))
    for key, n, d in (("current", stop, "c"), ("previous", first - 1, "d")):
        record = dict(
            world=8,
            seed=42,
            step=n,
            hours=n / 45,
            pins=[n],
            tokens=b.positions(n),
            source=b.SOURCE,
            release_sha256=b.RELEASE,
            inventory=b.INVENTORY,
            sha256=d * 64,
            recipe=dict(
                seed=42, cycle=4, id=rid, arm=arm, architecture=dict(rounds=2, hierarchy=False)
            ),
        )
        sidecars[key] = save(out / f"step-{n:06d}.json", record)
    profile = dict(
        stage=w.STAGES.index(stage),
        width=stage.width,
        warmup=20,
        measured=100,
        first=first + 20,
        last=stop,
        median_throughput=2 * stage.width,
        median_seconds=8,
        training_throughput=2 * stage.width,
        peak_board_gib=16,
        peak_reserved_gib=12,
        peak_board_fraction=0.2,
        mean_board_fraction=0.15,
        mean_gpu_busy=0.892,
        gpu_busy_samples=100,
        trainer_hours=100 / 45,
    )
    sidecars["profile"] = save(out / f"profile-{stage.width}.json", profile)
    intervals = b.aligned(list(rows.values()), enumerate(events.values()))
    receipt = dict(
        arm=arm,
        step=stop,
        previous=first - 1,
        width=stage.width,
        seed=42,
        protocol=b.PROTOCOL,
        version="cycle-four-checkpoint-v1",
        updates_sha256=seal.hexdigest(),
        sidecars=sidecars,
        checkpoint="c" * 64,
        previous_checkpoint="d" * 64,
        positions=b.positions(stop),
        bytes=100,
        interval=b.stats(list(rows.values()), first - 1, stop),
        sensor_windows=b.digest(intervals),
        periodic=b.measure._gpu(ledger, intervals),
        sensor_intervals=len(intervals),
        development_nll=4.1,
        cumulative_optimizer_gpu_hours=3,
        cumulative_trainer_gpu_hours=4,
        implementation=b.digest([b.file_hash(Path(x.__file__)) for x in (b, b.measure, b.cost)]),
        reported_gate=None,
    )
    return receipt, out, ledger


class Comparison(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_profiles(self):
        for stage in w.WIDER.values():
            with self.subTest(width=stage.width):
                root = self.root / str(stage.width)
                receipt, _, _ = generated(root, stage)
                w.public.verify(receipt)
                result = w._one(root, "F2", stage, receipt)
                self.assertEqual(result["coverage"]["regular"], 99)
                self.assertEqual(result["accepted"]["snapshots"], 396)
                self.assertEqual(result["clock"]["excluded_eval"], 1)
                self.assertEqual(result["equal_update"], result["regular_only"])
                self.assertEqual(result["endpoint_minus_periodic_pp"]["mean"], 56.5)
                self.assertEqual(result["equal_update"]["mean_card_range_pp"], 7)
                self.assertEqual(result["per_card"][7]["mean_used_gib"], 9.75)
                self.assertEqual(result["per_card"][0]["mean_watts"], 200)
                self.assertEqual(
                    result["equal_update"]["estimated_board_mj_per_position"],
                    1000 * 8 * 235 * 8 / (16 * stage.width),
                )
                self.assertNotIn("hidden", json.dumps(result))

    def test_pins_and_comparison(self):
        stage = w.STAGES[2]
        receipt, _, _ = generated(self.root, stage)
        path = self.root / "boundary.json"
        pin = save(path, receipt)
        # Add the earlier profile in the same stream. Rebuild its expected paired
        # evidence with the old CSV reader and independently generated fixtures.
        old, out, ledger = generated(self.root / "past", w.BASE)
        profile, _, spans, clock, _ = w._records(out, "F2", w.BASE, old)
        file = ledger / "001" / "gpu.csv"
        groups = audit._groups(file, spans[0].start, spans[-1].end)
        samples, monitor = audit.align(spans, [groups])
        reference = dict(clock=clock, monitor=monitor, **audit.paired(spans, samples))
        for directory in ("activity_phase", "width_checks"):
            (self.root / directory).mkdir()
        phase = save(
            self.root / "activity_phase/summary.json",
            dict(stages={"65536": {"arms": {"F2": reference}}}),
        )
        previous = save(
            self.root / "width_checks/profile-8954.json", dict(readers={"F2": {"profile": profile}})
        )
        dest = self.root / "results" / out.name
        for f in out.glob("*.json"):
            (dest / f.name).write_bytes(f.read_bytes())
        train = dest / "training.jsonl"
        train.write_bytes(
            (out / "training.jsonl").read_bytes()
            + b"".join(train.read_bytes().splitlines(keepends=True)[8954:])
        )
        log = dest / "cost.jsonl"
        log.write_bytes((out / "cost.jsonl").read_bytes() + log.read_bytes())
        monitor = self.root / "ledger" / ledger.name / "001" / "gpu.csv"
        monitor.write_bytes(file.read_bytes() + monitor.read_bytes())
        with (
            mock.patch.object(w.public, "report", return_value={("F2", 8954): old}),
            mock.patch.multiple(w, HERE=self.root / "width_activity", PRIOR=previous, OLD=phase),
        ):
            result = w.compare(self.root, "F2", stage.width, boundary=path, expected=pin)
            self.assertEqual(result["positions_per_second_ratio"], 2)
            self.assertEqual(result["wider_minus_baseline"]["periodic_busy_pct"], 0)
            self.assertEqual(
                result["baseline"]["equal_update"]["estimated_board_mj_per_position"],
                2 * result["wider"]["equal_update"]["estimated_board_mj_per_position"],
            )
            for kw in ({}, {"boundary": path}, {"boundary": path, "expected": "0" * 64}):
                with self.assertRaises(ValueError):
                    w.compare(self.root, "F2", stage.width, **kw)

    def test_evaluation_exclusion(self):
        stage = w.STAGES[4]
        receipt, out, _ = generated(self.root, stage)
        path = out / "training.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        lines[-2] = json.dumps(dict(json.loads(lines[-2]), dev=4.2)).encode() + b"\n"
        path.write_bytes(b"".join(lines))
        receipt["updates_sha256"] = sha256(b"".join(lines[-120:])).hexdigest()
        with self.assertRaisesRegex(ValueError, "changed update range"):
            w._records(out, "F2", stage, receipt)

    def test_reject_mismatches(self):
        stage = w.STAGES[2]
        receipt, out, ledger = generated(self.root, stage)
        for k, v in (
            ("step", stage.start + 120),
            ("previous", stage.start),
            ("width", 65536),
            ("arm", "H2"),
            ("sensor_windows", "a" * 64),
            ("updates_sha256", "b" * 64),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                w._one(self.root, "F2", stage, dict(receipt, **{k: v}))
        cost = out / "cost.jsonl"
        lines = cost.read_bytes().splitlines(keepends=True)
        for damaged in (lines + [lines[-1]], lines[1:], lines[::-1]):
            cost.write_bytes(b"".join(damaged))
            with self.assertRaises(ValueError):
                w._one(self.root, "F2", stage, receipt)
        cost.write_bytes(b"".join(lines))
        file = ledger / "001" / "gpu.csv"
        file.write_text(file.read_text().replace(",8192,", ",8191,"))
        with self.assertRaises(ValueError):
            w._one(self.root, "F2", stage, receipt)

    def test_equal_updates_and_gaps(self):
        spans = [audit.Window(i, i + 6, 90) for i in (0, 10, 20)]
        readings = [(1, 10), (3, 10), (5, 10), (11, 90)]
        cards = {t: [(b, 1024, 81920, 100)] * 8 for t, b in readings}
        streams = [[[(t, (b, 100))] * 8 for t, b in readings]]
        samples, _ = audit.align(spans, streams)
        r = w._summarize(spans, samples, cards, [6] * 3, 1024)
        self.assertEqual(r["coverage"]["missing"], 1)
        self.assertEqual(r["coverage"]["regular"], 1)
        self.assertEqual(r["equal_update"]["periodic_busy_pct"], 50)
        self.assertEqual(r["regular_only"]["periodic_busy_pct"], 10)

    def test_clock_order_skew_and_crossing(self):
        path = self.root / "gpu.csv"

        def group(t, skew=0):
            return [sensor(t + skew * (i == 7), i) for i in range(8)]

        for invalid in (
            group(1)[:-1],
            group(1)[::-1],
            group(1) * 2,
            group(1, 2) + group(2),
            group(1, 2.01),
        ):
            path.write_text("".join(invalid))
            with self.assertRaises(ValueError):
                list(w._groups(path, 0, 6, {}, sha256()))
        # A slow read bracketed by non-overlapping polls cannot enter
        # the accepted sample even when all its cards fall inside the step.
        path.write_text("".join(group(1) + group(3, 4.34) + group(9.35)))
        accepted, monitor = audit.align(
            [audit.Window(0, 10, 100)], [w._groups(path, 0, 10, {}, sha256())]
        )
        self.assertEqual([s.first for s in accepted[0]], [1, 9.35])
        self.assertEqual(monitor["skewed_snapshots"], 1)
        self.assertGreater(monitor["max_board_skew_ms"], 4300)
        for items in (
            group(1) + group(3, 4.34) + group(7),
            group(1) + group(3, 4.34),
            group(1, 1.1) + group(2, 4.34) + group(9),
        ):
            path.write_text("".join(items))
            with self.assertRaises(ValueError):
                list(w._groups(path, 0, 10, {}, sha256()))
        path.write_text("".join(group(1) + group(2, 0.2) + group(4, 0.02)))
        accepted, monitor = audit.align(
            [audit.Window(0, 4, 100)], [w._groups(path, 0, 4, {}, sha256())]
        )
        self.assertEqual(len(accepted[0]), 1)
        self.assertEqual(monitor["skewed_snapshots"], 1)
        self.assertEqual(monitor["crossing_snapshots"], 1)
