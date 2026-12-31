"""Generated receipts and shape-only models. No archive, device or scheduler access."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import model
from architecture import mass_audit, corruption
from state_loop.model import make
from cycle_four import train
from data import read, save, sha
from evaluation.long_context import digest
from state_loop.recipe import Recipe, design
from training import audit, config, execution, qualification
from state_profiles import verify


def worker(n):
    phases = ("inputs", "targets", "forward", "backward", "clip", "optimizer")
    op = {"aten.mm.float32": {"calls": 1, "matrix_flops": 1234567}}
    ops = {k: {"aten.add": {"calls": 1}} for k in phases}
    ops.update(targets=op, forward=op, backward=op, backward_grad_enabled=op)
    return dict(
        ops=ops,
        logical_bytes=dict(
            parameters=802773772,
            gradients=802108172,
            optimizer=1604217292,
            buffers=409600,
            teacher=798543360,
        ),
        instrumented_phase_seconds=dict.fromkeys(phases, 0.25),
        process_peak_rss_bytes=2**30,
        allocated_peak_bytes=2**31,
        reserved_peak_bytes=2**32,
        mass_audit=dict(
            batches=1 if n == 16384 else n // 2048,
            coordinates=(n - 64) * (32 if n == 16384 else 16),
            nonpositive=0,
            flagged=0,
            nonfinite=0,
            eps_multiple=16,
        ),
    )


class Fixture:
    def __init__(self, out, step):
        self.out = out
        self.proofs = {}
        self.step = step
        rec = Recipe(**design("D2"))
        save(
            out / "run.json",
            dict(
                recipe=rec.fixed(),
                requested=11778,
                seed=42,
                world=8,
                inventory=config.INVENTORY,
                long_dev=config.LONG_DEV,
                params=200693443,
                trainable=200527043,
                teacher_params=199635840,
            ),
        )
        save(out / "latest.json", dict(step=step))
        total, rows = 0, []
        with (out / "training.jsonl").open("w") as stream:
            for i, (stage, n, b) in enumerate(config.STEPS[:step], 1):
                total += n * b
                delta = i - config.STARTS[stage]
                if delta == 0:
                    rows = []
                row = dict(step=i, tokens=total, stage=stage, width=n, batch=b)
                if delta < 120:
                    seconds = 1.5 + i % 10
                    row.update(
                        seconds=seconds,
                        throughput=n * b / seconds,
                        hours=i / 40,
                        packed=rec.policy if stage == 0 else None,
                        denoise=4.0,
                        grad=0.35,
                        answers=4.0,
                        state_loss=1.0,
                        objective=4.01,
                        router=0.0,
                        mean_gpu_busy=None if i % 51 == 0 else 0.93,
                        mean_board_fraction=0.80,
                        peak_board_fraction=0.92,
                        allocated_gib=60.0,
                        reserved_gib=65.0,
                        board_gib=73.0,
                    )
                    rows.append(row)
                stream.write(json.dumps(row) + "\n")
                if delta == 1:
                    trace = execution.combine(
                        [worker(n) for _ in range(8)], i, dict(row, seconds=20.0), row
                    )
                    file = out / f"execution-{n}.json"
                    save(file, trace)
                    state = torch.zeros(11523)
                    checks = [qualification.replay_check(row, row, state, state) for _ in range(8)]
                    proof = dict(step=i, execution_sha256=sha(file), checks=checks)
                    save(out / f"replay-{n}.json", proof)
                    self.proofs[str(stage)] = proof
                if delta == 119:
                    profile = qualification.summarize(rows, stage)
                    save(out / f"profile-{n}.json", profile)
                    save(out / f"cost-profile-{n}.json", execution.rates(trace, profile))

    def verify(self):
        return verify(self.out, step=self.step, replays=self.proofs)

    def change_trace(self, operation, *, repin=True):
        stage, n, _ = config.STEPS[self.step - 1]
        file = self.out / f"execution-{n}.json"
        trace = read(file)
        operation(trace)
        save(file, trace)
        if repin:
            proof = self.proofs[str(stage)]
            proof["execution_sha256"] = sha(file)
            save(self.out / f"replay-{n}.json", proof)


class Profiles(unittest.TestCase):
    def make(self, step):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        return Fixture(Path(tmp.name), step)

    def test_expected_dimensions(self):
        for arm in ("P1", "P2", "D1", "D2"):
            with torch.device("meta"):
                student = Recipe(**design(arm)).build()
            active = [p for p in student.parameters() if p.requires_grad]
            self.assertEqual(sum(3 * min(p.numel(), 16) + 1 for p in active), 11523)
            self.assertEqual(len(active), 237)
            self.assertEqual(sum(p.numel() for p in active), 200527043)
            self.assertEqual(sum(p.numel() for p in student.parameters()), 200693443)
            self.assertEqual(sum(p.numel() for p in student.buffers()), 102400)
        with torch.device("meta"):
            teacher = model.LaLaLanD(model.pilot(True))
        self.assertEqual(sum(p.numel() for p in teacher.parameters()), 199635840)
        self.assertEqual(sum(p.numel() for p in teacher.buffers()), 0)

    @torch.no_grad()
    def test_packed_and_streamed_coverage(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            m = make("D2", "tiny")
            for packed in (True, False):
                records = []
                with mass_audit.sample(records):
                    for count in [4] if packed else [1, 1]:
                        x = torch.randint(96, (count, 160))
                        args = corruption(x, torch.zeros_like(x), 42, decoder="ar")
                        m(
                            x,
                            *args,
                            ck=False,
                            teacher=torch.randn(count, 160, 32),
                            policy=(12, 1024, 65) if packed else None,
                            segment=64,
                        )
                mass = mass_audit.summary(records)
                self.assertEqual(mass["coordinates"], (4 if packed else 2) * (5 - 2) * 32)
                self.assertEqual(mass["batches"], 1 if packed else 6)

    def test_all_widths_and_inherited_digest(self):
        f = self.make(11778)
        profiles = f.verify()
        self.assertEqual(list(profiles), ["16384", "65536", "131072", "262144", "524288"])
        for width, pin in profiles.items():
            original = audit.profiles([f.out], int(width))["profiles"][0]
            self.assertEqual(pin, digest(original))
        self.assertEqual(profiles["524288"], digest(train.profile(f.out)))
        path = f.out / "cost-profile-16384.json"
        save(path, dict(read(path), sample_step=3))
        with self.assertRaises(ValueError):
            f.verify()

    def test_early_pause(self):
        for step in (1, 2, 119, 120, 8834, 8835, 8836, 8953, 8954):
            with self.subTest(step=step):
                f = self.make(step)
                save(f.out / "restart-8834.json", {"unrelated": True})
                profiles = f.verify()
                self.assertEqual(len(profiles), int(step >= 120) + int(step >= 8954))
                if profiles:
                    self.assertEqual(profiles[list(profiles)[-1]], digest(train.profile(f.out)))
                broken = deepcopy(f.proofs)
                if step in (1, 8835):
                    broken[str(len(broken))] = {}
                else:
                    broken.popitem()
                with self.assertRaisesRegex(ValueError, "replay horizon"):
                    verify(f.out, step=step, replays=broken)

    def test_second_update_even_before_profile(self):
        f = self.make(8836)
        f.change_trace(lambda t: t.update(world=7), repin=False)
        with self.assertRaisesRegex(ValueError, "execution digest"):
            f.verify()
        for patch_trace in (
            lambda t: t["workers"][7].update(rank=6),
            lambda t: t["workers"][1]["mass_audit"].update(flagged=1),
            lambda t: t["workers"][2]["mass_audit"].update(coordinates=1),
            lambda t: t["workers"][3]["logical_bytes"].update(teacher=0),
            lambda t: t.update(positions=1),
            lambda t: t.update(replay_seconds=100.0),
            lambda t: t["total"].update(matrix_flops=1),
            lambda t: t["operators"].pop("targets"),
        ):
            f = self.make(2)
            f.change_trace(patch_trace)
            with self.assertRaises(ValueError):
                f.verify()

    def test_bad_replay_measurements(self):
        f = self.make(2)
        path = f.out / "replay-16384.json"
        original = read(path)
        for change in (
            dict(values=11522),
            dict(max_abs=-1.0),
            dict(exact=True),
            dict(loss_differences={}),
            dict(loss_differences=dict(original["checks"][0]["loss_differences"], state_loss=0.5)),
        ):
            edited = deepcopy(original)
            edited["checks"][0].update(change)
            save(path, edited)
            with self.assertRaisesRegex(ValueError, "replay binding"):
                f.verify()
            with self.assertRaisesRegex(ValueError, "replay measurements"):
                verify(f.out, step=2, replays={"0": edited})

    def test_independent_profile_and_rows(self):
        f = self.make(120)
        result = audit.profiles([f.out], 16384)
        result["profiles"][0]["training_throughput"] += 1
        with (
            patch.object(audit, "profiles", return_value=result),
            self.assertRaisesRegex(ValueError, "record disagreement"),
        ):
            f.verify()
        path = f.out / "training.jsonl"
        lines = path.read_text().splitlines()
        for i, changed in ((4, dict(tokens=0)), (28, dict(throughput=1.0)), (3, dict(stage=1))):
            tampered = lines.copy()
            tampered[i] = json.dumps(dict(json.loads(lines[i]), **changed))
            path.write_text("\n".join(tampered) + "\n")
            with self.assertRaisesRegex(ValueError, "measurement"):
                f.verify()
