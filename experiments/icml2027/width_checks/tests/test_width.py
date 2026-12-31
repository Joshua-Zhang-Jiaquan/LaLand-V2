"""Independent synthetic JSON files. No trained examples, model imports or job activity."""

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import width_checks as audit


# Prior stage end, stage-opening profile stop, end, width, cumulative positions at end.
STAGES = (
    (10882, 11002, 11394, 131072, 7852516352),
    (11394, 11514, 11650, 262144, 8926258176),
    (11650, 11770, 11778, 524288, 10000000000),
)
PINS = [120, 128, 2048, 4096, 6144, 8834, 8954, 10882, 11002, 11394, 11514, 11650, 11770, 11778]
VERSION = "icml2027-execution-v2"


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def pin(x):
    return sha256(encode(x)).hexdigest()


def checks(restart):
    return [
        dict(
            values=11523,
            max_abs=0.0,
            loss_differences=dict(
                objective=0.0, denoise=0.0, answers=0.0, grad=0.0, router=0.0, state_loss=0.0
            ),
            **({"exact": True} if restart else {}),
        )
        for _ in range(8)
    ]


def execution(n, step):
    size = n * 16
    ops = {
        name: {"aten.mm": dict(matrix_flops=160 * size, calls=8)}
        for name in ("forward", "backward", "backward_grad_enabled")
    }
    ops.update(
        inputs={"aten.cat": dict(calls=2)},
        clip={"aten.norm": dict(calls=1)},
        optimizer={"AdamW.plain": dict(calls=8)},
    )
    phases = {name: deepcopy(next(iter(op.values()))) for name, op in ops.items()}
    total = dict(
        calls=35,
        matrix_flops=480 * size,
        scalar_flops_estimate=0,
        nonlinear_calls=0,
        unmodeled_float_outputs=0,
        fused_attention_rectangle_flops=0,
        fused_causal_savings_estimate=0,
    )
    workers = [
        dict(
            rank=i,
            matrix_flops=60 * size,
            allocated_peak_bytes=2**30,
            reserved_peak_bytes=2**31,
            process_peak_rss_bytes=2**30,
            logical_bytes=dict(
                parameters=802773132,
                gradients=802107532,
                optimizer=1604216012,
                buffers=0,
                teacher=0,
            ),
            instrumented_phase_seconds=dict(
                inputs=0.1, forward=0.2, backward=0.3, optimizer=0.4, clip=0.1, targets=0.0
            ),
            mass_audit=dict(
                batches=n // 2048,
                coordinates=(n - 64) * 16,
                nonfinite=0,
                nonpositive=0,
                flagged=0,
                eps_multiple=16,
            ),
        )
        for i in range(8)
    ]
    return dict(
        version=VERSION,
        step=step,
        positions=size,
        world=8,
        workers=workers,
        width=n,
        batch=16,
        phases=phases,
        total=total,
        operators=ops,
        replay_seconds=4.0,
        instrumented_seconds=5.0,
    )


def packets():
    # Derive packet width from the physical limit of 2**27 positions.
    releases = {1: ("screen", audit.SCREEN)}
    i = 1
    for steps, batch, n in (
        (8833, 32, 16384),
        (1, 16, 15936),
        (2048, 16, 65536),
        (512, 16, 131072),
        (256, 16, 262144),
        (128, 16, 524288),
    ):
        end = i + steps
        while i < end:
            releases.setdefault(i, (f"part-{i:05d}", pin(i)))
            i += min(128, 2**27 // (batch * n), end - i)
    return releases


PACKETS = packets()
INVENTORY = sha256("".join(h for _, h in PACKETS.values()).encode()).hexdigest()


class Fixture:
    def __init__(self, root, stage=2, tail=False, arm="F1", held=False):
        base, profile, end, n, final = STAGES[stage - 2]
        start, stop = (profile, end) if tail else (base, profile)
        self.start, self.stop, self.step, self.n, self.arm = start, stop, base + 2, n, arm
        rid = self.rid = f"iterative-v4-{arm.lower()}-s42"
        self.out = root / rid
        self.out.mkdir(exist_ok=True)
        self.status = "held at development gate" if held else "complete"
        arch = dict(
            hierarchy=arm[0] == "H",
            rounds=int(arm[1]),
            retrieval="lexical",
            memory="additive",
            decoder="ar",
            correction="surviving",
            copy_dim=64,
            adjusted=True,
            supervision="none",
            refinement="deterministic",
        )
        config = dict(
            arch,
            alignment=True,
            teacher_supervision=False,
            query_mode="evolving",
            local_window=256,
            block_size=32,
            page_size=16,
            d_model=640,
            n_heads=10,
            kv_heads=2,
        )
        if arm[1] == "2":
            config["correction_logit"] = -3.0
        recipe = dict(
            id=rid,
            seed=42,
            arm=arm,
            cycle=4,
            stream={},
            policy=[12, 1024, 65],
            architecture=dict(arch, size="200m"),
            model="research",
            answer_weight=0.05,
            answer_norm=True,
            router_weight=0.0,
            state_weight=0.0,
            teacher_sha256=None,
            pin_hours=[24.0],
            pin_steps=PINS,
        )
        common = dict(
            recipe=recipe,
            config=config,
            release_sha256=audit.RELEASE,
            source=audit.SOURCE,
            seed=42,
            world=8,
            inventory=INVENTORY,
            screen=audit.SCREEN,
            long_dev=audit.LONG_DEV,
            annotations=None,
        )
        self.run = dict(
            common, params=200693283, trainable=200526883, teacher_params=0, requested=stop
        )
        self.trace = execution(n, self.step)
        self.replay = dict(step=self.step, checks=checks(False))
        size = n * 16

        def hours(i):
            return 100.0 + 0.012 * (i - base)

        def position(i):
            return final - (end - i) * size

        def point(i):
            proofs = {str(j): {"prior": j} for j in range(stage)}
            if i > base:
                proofs[str(stage)] = self.replay
            return dict(
                common,
                step=i,
                tokens=position(i),
                sha256=pin(["point", i]),
                hours=hours(i),
                pins=PINS + [4000],
                cost_steps={"24.0": 4000},
                data=dict(v for j, v in PACKETS.items() if j <= i),
                replays=proofs,
            )

        self.before = point(start)
        self.second = point(self.step)
        self.after = point(stop)
        if held:
            self.after["blocked"] = stop
            self.write("blocked", dict(step=stop, reason="development gate"))
        self.latest = dict(file=f"step-{stop:06d}.pt", step=stop, sha256=self.after["sha256"])
        (self.out / self.latest["file"]).write_bytes(b"opaque payload")
        cursor = dict(file=f"step-{start:06d}.pt", step=start, sha256=self.before["sha256"])
        self.probe = dict(
            checkpoint=cursor.copy(),
            world=8,
            bucket_cap_mb=64,
            discarded_positions=2 * size,
            credited_positions=2 * size,
            updates=[dict(step=i, checks=checks(True)) for i in (start + 1, start + 2)],
        )
        self.rows = {}
        for i in range(base + 1, stop + 1):
            t = (position(i) - 33554432) / (10**10 - 33554432)
            secs = 2.0 if i % 2 else 4.0
            row = dict(
                step=i,
                tokens=position(i),
                stage=stage,
                batch=16,
                width=n,
                packed=None,
                lr=3e-4 * (0.55 + 0.45 * math.cos(t * math.pi)),
                hours=hours(i),
                seconds=secs,
                throughput=size / secs,
                denoise=3.0,
                answers=4.0,
                objective=3.05,
                answer_count=250,
                router=0.0,
                state_loss=0.0,
                grad=0.8,
                background=0.2,
                allocated_gib=60.0,
                reserved_gib=65.0,
                board_gib=70.0,
                peak_board_fraction=0.88,
                mean_board_fraction=0.85,
                mean_gpu_busy=0.95,
            )
            if i in PINS or i % 128 == 0:
                row.update(dev=3.1, dev_metric="causal", board_with_dev_gib=70.1)
            self.rows[i] = row

        self.clock = []

        def add(i, name, offset):
            self.clock.append(
                dict(
                    attempt="b" * 32 if i == start else "c" * 32,
                    hours=hours(i) + offset,
                    epoch=1800000000.0 + 450 * (hours(i) + offset),
                    event=name,
                    step=i,
                )
            )

        add(start, "exit", 0.0004)
        for i in range(start + 1, stop + 1):
            if i == self.step:
                add(i, "replayed", -0.0001)
            add(i, "update", 0.0001)
            if i <= base + 2 or i % 128 == 0 or i == stop:
                add(i, "checkpoint", 0.0002)
            if i <= base + 2:
                add(i, "restored", 0.0003)
        add(stop, "exit", 0.0004)

        rate = size / 3.0
        self.profile = dict(
            stage=stage,
            width=n,
            warmup=20,
            measured=100,
            first=base + 21,
            last=profile,
            median_throughput=size * 0.375,
            median_seconds=3.0,
            training_throughput=rate,
            peak_board_gib=70.0,
            peak_reserved_gib=65.0,
            peak_board_fraction=0.88,
            mean_board_fraction=0.85,
            mean_gpu_busy=0.95,
            gpu_busy_samples=100,
            trainer_hours=hours(profile) - hours(base + 20),
        )
        self.cost = dict(
            version=VERSION,
            sample_step=self.step,
            width=n,
            sampled_positions=size,
            world=8,
            matrix_flops_per_position=480.0,
            unmasked_matrix_flops_per_position=480.0,
            estimated_global_matrix_tflops=size * 160 / 1e12,
            estimated_per_gpu_matrix_tflops=size * 20 / 1e12,
            measured_positions_per_second=rate,
            measured_peak_board_gib=70.0,
            mean_board_fraction=0.85,
            mean_gpu_busy=0.95,
        )
        if tail:
            prior, cost = self.profile, self.cost
        else:
            prior, cost = dict(width=n // 2), dict(marker="signed profile before the new stage")
            self.write(f"profile-{n//2}", prior)
            self.write(f"cost-profile-{n//2}", cost)
        self.ticket = dict(
            version="iterative-v4",
            commit=audit.COMMIT,
            release=audit.RELEASE,
            source=audit.SOURCE,
            billing=audit.BILLING,
            panel=pin("panel"),
            cases=pin("cases"),
            suffixes=pin("suffixes"),
            scores={rid: pin("dev")},
            canonical={rid: pin("anchor")},
            target_positions=10**10,
            minimum_hours=500,
            seed=42,
            minutes={rid: 120},
            attempts={rid: "006"},
            recipes={rid: pin(dict(recipe, steps=stop))},
            cursors={rid: pin(cursor)},
            profiles={rid: pin(dict(prior, cost=cost, id=rid, policy=None, stream=[4096, 16]))},
        )
        self.prefix = b"".join(b'{"step":%d}\n' % i for i in range(1, base))
        self.prefix += encode(dict(step=base, hours=hours(base), tokens=position(base))) + b"\n"

    def write(self, name, obj):
        (self.out / (name + ".json")).write_bytes(encode(obj))

    def flush(self):
        self.write("run", self.run)
        self.write("latest", self.latest)
        self.write(f"profile-{self.n}", self.profile)
        self.write(f"cost-profile-{self.n}", self.cost)
        self.write(f"restart-{self.start}", self.probe)
        self.write(f"execution-{self.n}", self.trace)
        self.replay["execution_sha256"] = pin(self.trace)
        self.write(f"replay-{self.n}", self.replay)
        for point in (self.before, self.after, self.second):
            self.write(f"step-{point['step']:06d}", point)
        (self.out / "status").write_text(self.status + "\n")
        (self.out / "cost.jsonl").write_bytes(b"".join(encode(x) + b"\n" for x in self.clock))
        (self.out / "training.jsonl").write_bytes(
            self.prefix + b"".join(encode(x) + b"\n" for x in self.rows.values())
        )

    def attest(self):
        self.flush()
        return audit.attest(self.out, self.arm, self.start, self.stop, self.ticket)


class Verify(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        inventory = patch.object(audit, "INVENTORY", INVENTORY)
        inventory.start()
        self.addCleanup(inventory.stop)

    def test_all_six_stops(self):
        for stage, (base, profile, end, n, final) in enumerate(STAGES, 2):
            for tail in (False, True):
                with self.subTest(stage=stage, tail=tail):
                    f = Fixture(
                        self.root, stage, tail, arm=("F1", "F2", "H1", "H2")[(stage * 2 + tail) % 4]
                    )
                    ticket = deepcopy(f.ticket)
                    r = f.attest()
                    self.assertEqual(f.ticket, ticket)
                    self.assertEqual(r["kind"], "stage_end" if tail else "profile")
                    self.assertEqual(
                        r["cumulative_positions"],
                        final if tail else final - (end - profile) * 16 * n,
                    )
                    self.assertEqual(r["positions"], 16 * n * (end - profile if tail else 120))
                    self.assertEqual(r["profile"]["measured"], 100)
                    self.assertEqual(r["trace"]["sample_step"], base + 2)
                    self.assertEqual(r["trace"]["workers"], 8)
                    self.assertEqual(r["allocation"]["updates"], end - profile if tail else 120)
                    self.assertAlmostEqual(
                        r["clock"]["instrumented_h100h"], 0.0 if tail else 5.0 / 450
                    )
                    self.assertEqual(r["trace"]["matrix_flops_per_position"], 480)
                    self.assertEqual(r["restart"]["rank_updates"], 16)
                    self.assertEqual(r["restart"]["discarded_positions"], 32 * n)
                    self.assertFalse(r["drift_alarm"])
                    self.assertAlmostEqual(r["clock"]["trainer_h100h"], 0.012 * (f.stop - f.start))
                    self.assertAlmostEqual(
                        r["clock"]["credited_update_h100h"], 3 * (f.stop - f.start) / 450
                    )
                    self.assertNotIn(str(self.root), json.dumps(r))
                    self.assertNotIn(f.ticket["cases"], json.dumps(r))
                    self.assertNotIn("dev", json.dumps(r))

    def test_runpy(self):
        f = Fixture(self.root)
        before = f.attest()
        fn = runpy.run_path(audit.__file__)["attest"]
        with patch.dict(fn.__globals__, INVENTORY=INVENTORY):
            self.assertEqual(fn(f.out, f.arm, f.start, f.stop, f.ticket), before)

    def test_stage_holds_and_incomplete_allocations(self):
        f = Fixture(self.root, 3, True, held=True)
        result = f.attest()
        self.assertEqual(result["status"], "held at development gate")
        self.assertNotIn("passed", result)
        f.status = "complete"
        with self.assertRaises(ValueError):
            f.attest()
        f = Fixture(self.root, held=True)
        with self.assertRaises(ValueError):
            f.attest()
        f = Fixture(self.root)
        for status in ["paused at checkpoint", "running", "starting", "held at development gate"]:
            f.status = status
            with self.assertRaises(ValueError):
                f.attest()
        f.status = "complete"
        f.rows.pop(f.stop)
        with self.assertRaises(ValueError):
            f.attest()

    def test_trust_boundaries(self):
        f = Fixture(self.root)
        f.flush()
        for arm, start, stop in [
            ("F2", 10882, 11002),
            ("f1", 10882, 11002),
            ("F1", 10882, 11394),
            ("F1", 10883, 11002),
            ("F1", 10882.0, 11002),
            ("F1", 10882, 11003),
        ]:
            with self.assertRaises(ValueError):
                audit.attest(f.out, arm, start, stop, f.ticket)
        for key in ("profiles", "recipes", "cursors"):
            with (
                patch.dict(f.ticket[key], {f.rid: pin("substitute")}),
                self.assertRaises(ValueError),
            ):
                f.attest()
        f.run["config"]["adjusted"] = False
        with self.assertRaises(ValueError):
            f.attest()
        f.run["config"]["adjusted"] = True
        f.before["sha256"] = pin("stale")
        with self.assertRaises(ValueError):
            f.attest()

    def test_mutated_training_and_cost(self):
        f = Fixture(self.root)
        for field, value in [
            ("answer_count", True),
            ("objective", 2.95),
            ("lr", 0.0003),
            ("throughput", 1.0),
            ("packed", False),
            ("batch", 32),
            ("width", 65536),
            ("peak_board_fraction", 0.99),
            ("hours", 999.0),
            ("reserved_gib", 81.0),
            ("grad", -1.0),
            ("answers", float("nan")),
        ]:
            with (
                self.subTest(field=field),
                patch.dict(f.rows[f.start + 3], {field: value}),
                self.assertRaises(ValueError),
            ):
                f.attest()
        for field, value in [
            ("step", f.stop),
            ("event", "checkpoint"),
            ("hours", 100.0),
            ("attempt", "d" * 32),
        ]:
            with (
                self.subTest(field=field),
                patch.dict(f.clock[1], {field: value}),
                self.assertRaises(ValueError),
            ):
                f.attest()
        with patch.dict(f.clock[-1], hours=200.0), self.assertRaises(ValueError):
            f.attest()
        f.clock.pop(4)
        with self.assertRaises(ValueError):
            f.attest()

    def test_missing_busy_and_headroom(self):
        f = Fixture(self.root)
        f.rows[f.stop]["mean_gpu_busy"] = None
        with self.assertRaises(ValueError):
            f.attest()
        f.profile.update(gpu_busy_samples=99, mean_gpu_busy=None)
        f.cost.update(mean_gpu_busy=None)
        self.assertIsNone(f.attest()["profile"]["mean_gpu_busy"])
        f.rows[f.stop]["peak_board_fraction"] = 0.968
        f.profile.update(peak_board_fraction=0.968)
        with self.assertRaises(ValueError):
            f.attest()

    def test_replay_signal(self):
        f = Fixture(self.root)
        r = f.probe["updates"][0]["checks"][7]
        r["max_abs"] = 1e-11
        with self.assertRaises(ValueError):
            f.attest()
        r["exact"] = False
        result = f.attest()
        self.assertFalse(result["drift_alarm"])
        self.assertEqual(result["restart"]["exact_rank_updates"], 15)
        r["max_abs"] = 1.1e-5
        self.assertTrue(f.attest()["drift_alarm"])
        r["max_abs"] = 1e-11
        f.replay["checks"][0]["loss_differences"]["answers"] = 0.001
        self.assertTrue(f.attest()["trace"]["drift_alarm"])
        f.replay["checks"][0]["loss_differences"]["answers"] = 0.1
        with self.assertRaises(ValueError):
            f.attest()

    def test_schedule_and_rank_mutations_even_with_refreshed_digests(self):
        f = Fixture(self.root)
        w = f.trace["workers"][1]
        for obj, key, wrong in [
            (f.probe, "bucket_cap_mb", 63),
            (f.probe, "credited_positions", 1),
            (f.probe["updates"][1], "step", f.step + 1),
            (f.probe["updates"][0], "checks", checks(True)[:-1]),
            (f.replay["checks"][0], "values", 11522),
            (f.replay, "checks", checks(False)[:-1]),
            (f.trace, "positions", f.n * 8),
            (f.trace, "world", 7),
            (f.trace, "step", f.step + 1),
            (f.trace, "instrumented_seconds", 1e6),
            (w, "matrix_flops", 1),
            (w, "rank", 0),
            (w["logical_bytes"], "buffers", 16),
            (w["mass_audit"], "coordinates", 0),
            (w["mass_audit"], "flagged", 1),
            (f.trace["operators"]["forward"]["aten.mm"], "calls", 9),
            (f.trace["phases"]["clip"], "calls", True),
            (f.trace["total"], "calls", 25),
            (f.cost, "measured_positions_per_second", 1.0),
            (f.profile, "median_throughput", 1.0),
            (f.after["data"], "part-10883", pin("changed")),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(obj, {key: wrong}),
                self.assertRaises(ValueError),
            ):
                f.attest()

    def test_fused_attention(self):
        f = Fixture(self.root)
        size = f.n * 16
        item = f.trace["operators"]["forward"].pop("aten.mm")
        f.trace["operators"]["forward"][
            "aten._efficient_attention_forward.rectangle.bfloat16"
        ] = item
        for saved in [0, 8 * size]:
            for totals in [item, f.trace["phases"]["forward"], f.trace["total"]]:
                totals.update(
                    fused_attention_rectangle_flops=24 * size, fused_causal_savings_estimate=saved
                )
            f.cost["unmasked_matrix_flops_per_position"] = 480.0 + saved / size
            self.assertEqual(
                f.attest()["trace"]["unmasked_matrix_flops_per_position"], 480.0 + saved / size
            )
        f.cost["unmasked_matrix_flops_per_position"] = 480.0
        with self.assertRaises(ValueError):
            f.attest()

    def test_final_packet_root(self):
        f = Fixture(self.root, 4, True)
        for point in (f.before, f.after):
            point["data"]["part-11763"] = pin("other release")
        with self.assertRaisesRegex(ValueError, "inventory"):
            f.attest()

    def test_closed_files_only(self):
        f = Fixture(self.root)
        f.flush()

        def reject():
            with self.assertRaises(ValueError):
                audit.attest(f.out, f.arm, f.start, f.stop, f.ticket)

        link = self.root / "alias"
        link.symlink_to(f.out, target_is_directory=True)
        with self.assertRaises(ValueError):
            audit.attest(link, f.arm, f.start, f.stop, f.ticket)
        (f.out / "latest.json").write_text('{"step":0,"step":1}')
        reject()
        f.flush()
        with (f.out / f"execution-{f.n}.json").open("ab") as stream:
            stream.write(b" ")
        reject()
        f.flush()
        probe = f.out / f"restart-{f.start}.json"
        original = self.root / "original.json"
        probe.rename(original)
        probe.symlink_to(original)
        reject()
        probe.unlink()
        original.rename(probe)
        (f.out / f.latest["file"]).unlink()
        reject()
