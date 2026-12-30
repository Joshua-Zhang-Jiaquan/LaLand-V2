"""Model-free traces with an independent per-call shape calculation."""

from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from attention_account import account as a
from attention_account.__main__ import main


def sample(slot):
    dense = slot == 34
    suffix = "upper_left" if dense else "rectangle"
    # Dense packs four rows. Banded flattens two tiles with four rows.
    pairs = 4 * 10 * sum(range(1, 16385)) if dense else 8 * 10 * 128 * 1151
    rectangle = 4 * 10 * 16384**2 if dense else pairs
    ops = {p: {"aten.synthetic": dict(calls=8, unmodeled_float_outputs=11)} for p in a.PHASES}
    for phase, count in zip(
        ("forward", "backward", "backward_grad_enabled"),
        (224, 224, 128) if dense else (14336, 14336, 11264),
        strict=True,
    ):
        backward = phase == "backward"
        op = "aten._scaled_dot_product_cudnn_attention" + ("_backward" if backward else "")
        op += f".{suffix}.bfloat16"
        unit = 2 * 64 * (5 if backward else 2) * count
        row = dict(calls=count, matrix_flops=unit * pairs, nonlinear_calls=count * pairs)
        row[a.RECT] = unit * rectangle
        if dense:
            row[a.SAVED] = unit * (rectangle - pairs)
        ops[phase][op] = row
        ops[phase]["aten.mm.bfloat16"] = dict(calls=16, matrix_flops=16384 * 640 * 640 * 2)
    phases = {
        k: {j: sum(r.get(j, 0) for r in part.values()) for j in set().union(*part.values())}
        for k, part in ops.items()
    }
    total = {j: sum(row.get(j, 0) for row in phases.values()) for j in a.FIELDS}
    return dict(
        a.HEADER,
        operators=ops,
        phases=phases,
        total=total,
        instrumented_seconds=7.0,
        replay_seconds=3.0,
        workers=[dict(rank=i, matrix_flops=total["matrix_flops"] // 8) for i in range(8)],
    )


def export(root, slot):
    # Reuse only the published S34 report format. Both execution records and
    # measured rates below are synthetic. No private campaign files are read.
    public = Path(__file__).resolve().parents[4] / "results/icml2027/screens/s34-dense-s42.json"
    report = a.load(public.read_bytes())
    name, request = a.REQUESTS[slot]
    report["receipt"].update(id=name, spec=request)
    recipe = report["recipe"]
    recipe["id"] = name
    if slot == 35:
        recipe["policy"][0] = 6
        recipe["architecture"].update(family="window", window=1024, tile=128)
        dev = report["intervals"][-1]["development"]
        dev["family"] = dev["linked"]["family"] = "window"
    profile = report["profiles"][0]
    trace = sample(slot)
    counters = trace["total"]
    raw = a.encode(trace)
    profile["replay"]["execution_sha256"] = a.sha(raw)
    unit = counters["matrix_flops"] / 524288
    rate = 300000.0 if slot == 34 else 240000.0
    profile["profile"]["training_throughput"] = rate
    profile["cost"].update(
        measured_positions_per_second=rate,
        matrix_flops_per_position=unit,
        unmasked_matrix_flops_per_position=unit + counters[a.SAVED] / 524288,
        estimated_global_matrix_tflops=unit * rate / 1e12,
        estimated_per_gpu_matrix_tflops=unit * rate / 1e12 / 8,
    )
    (root / (name + ".json")).write_bytes(a.encode(report))
    target = root / name
    target.mkdir()
    (target / "execution-16384.json").write_bytes(raw)
    return target


class Accounts(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dense, self.window = (export(self.root, slot) for slot in (34, 35))

    def build(self):
        return a.build(self.root, self.dense, self.window)

    def test_deterministic_pair_and_public_verification(self):
        payload = self.build()
        self.assertEqual(payload, self.build())
        for opts in ({}, dict(dense=self.dense, window=self.window)):
            self.assertEqual(
                a.verify(payload, self.root, sha256=a.sha(payload), **opts), a.sha(payload)
            )
        data = a.load(payload)
        self.assertEqual(data["window_over_dense"]["measured_positions_per_second"], 0.8)
        self.assertEqual(data["window"]["total"]["unmodeled_float_outputs"], 66)
        self.assertEqual(data["dense"]["total"][a.SAVED] / a.N, 2390607360)
        self.assertEqual(data["window"]["attention"]["total"]["calls"], 39936)
        self.assertEqual(
            data["window"]["attention"]["visible_pairs_per_head"],
            sum(min(1024, i) for i in range(1, 16385)),
        )
        self.assertNotIn(b"workers", payload)
        self.assertNotIn(b"aten.synthetic", payload)

    def test_conflicting_counts(self):
        for field in ("phase", "total", "rank", "worker", "type", "schema"):
            record = sample(34)
            if field == "phase":
                record["phases"]["inputs"]["calls"] += 1
            elif field == "total":
                record["total"]["matrix_flops"] += 1
            elif field == "rank":
                record["workers"][1]["rank"] = 0
            elif field == "worker":
                record["workers"][1]["matrix_flops"] -= 1
            elif field == "type":
                record["operators"]["forward"]["aten.synthetic"]["calls"] = True
            else:
                record["operators"]["forward"]["aten.synthetic"]["private"] = 1
            raw = a.encode(record)
            with self.subTest(field=field), self.assertRaises(ValueError):
                a.trace(raw, a.sha(raw), a.geometry(34))

    def test_balanced_tampering(self):
        for field in ("calls", "matrix_flops", "mask"):
            trace = sample(35)
            part = trace["operators"][a.RECOMPUTE]
            key = next(k for k in part if "attention" in k)
            if field == "mask":
                part[key.replace("rectangle", "upper_left")] = part.pop(key)
            else:
                part[key][field] -= 1
                part["aten.mm.bfloat16"][field] += 1
            raw = a.encode(trace)
            with self.subTest(field=field), self.assertRaises(ValueError):
                a.trace(raw, a.sha(raw), a.geometry(35))

    def test_raw_and_public_pins(self):
        raw = self.build()
        path = self.dense / "execution-16384.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "execution digest"):
            self.build()
        out = a.load(raw)
        out["window"]["attention"]["phases"]["forward"]["calls"] += 1
        altered = a.encode(out)
        for pin in (a.sha(raw), a.sha(altered)):
            with self.assertRaises(ValueError):
                a.verify(altered, self.root, sha256=pin)
        with self.assertRaises(ValueError):
            a.verify(raw, self.root, sha256=a.sha(raw), dense=self.dense)
        with self.assertRaises(ValueError):
            a.load(b'{"sample":1,"sample":1}')

    def test_report(self):
        path = self.root / (a.REQUESTS[35][0] + ".json")
        source = path.read_bytes()
        for key in ("recipe", "profile", "replay", "rate"):
            report = a.load(source)
            record = report["profiles"][0]
            if key == "recipe":
                report["recipe"]["architecture"]["tile"] = 256
            elif key == "profile":
                record["profile"]["last"] = 119
            elif key == "replay":
                record["replay"]["checks"].pop()
            else:
                record["cost"]["measured_positions_per_second"] = 1
            path.write_bytes(a.encode(report))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.build()

    def test_cli_readback(self):
        def run(*args):
            args = ["attention_account", *args, "--reports", str(self.root)]
            with patch("sys.argv", args), redirect_stdout(StringIO()) as stdout:
                main()
                return stdout.getvalue().strip()

        roots = ["--dense", str(self.dense), "--window", str(self.window)]
        x, y = [self.root / name for name in ("a.json", "b.json")]
        pin = run("build", *roots, "--out", str(x))
        self.assertEqual(pin, run("build", *roots, "--out", str(y)))
        self.assertEqual(x.read_bytes(), y.read_bytes())
        args = ["verify", "--result", str(x), "--sha256", pin]
        self.assertEqual(pin, run(*args))
        self.assertEqual(pin, run(*args, *roots))
