"""Synthetic CPU fixtures only. No data, model or trainer dependencies."""

import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import source_131_verify as v
from source_131_verify.estimates import difference, endpoint, table


def raw(step):
    channels = [6, 8, 7, 9, 5, 7, 7, 8, 5, 7, 4, 8, 9, 9, 12, 8, 9, 4]
    x = np.broadcast_to(
        np.array(channels, dtype="<f4")[None, None, :, None, None], (36, 2, 18, 8, 32)
    ).copy()
    # Within-pair effects cancel. Independent direction resampling would widen CIs.
    x[:, 0, 0] += 1
    x[:, 1, 0] -= 1
    if step == 11394:
        for k in (11, 15):
            x[:3, :, k, :, 0] += 3
            x[3:, :, k, :, 0] += 1
    return x, np.zeros((36, 2, 7, 8), dtype=bool)


def with_repeats(results):
    means = {k: t["mean"] for k, t in results["effects"]["all"].items()}
    groups = {
        k: dict(blocks=n, means=means)
        for k, n in (("neither", 537), ("repeated", 39), ("no_full_match", 564))
    }
    return dict(**results, repetition=groups)


def write(path, obj):
    data = (json.dumps(obj, sort_keys=True) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def archive(root, step):
    folder = root / str(step)
    folder.mkdir()
    header = dict(
        version="source-131-f2-v1",
        step=step,
        seed=42,
        arm="F2",
        split="training",
        inputs=v.INPUTS,
        sources=v.SOURCE,
        reader=sorted(v.readers("stub"))[0],
        torch="stub",
        numpy="stub",
        not_before=11395,
        scored=131072,
        trained=(65536 if step == 10882 else 131072),
        precision="cpu-bf16",
        checkpoint=v.digest(step),
        profile=v.digest([step]),
        gate_chains={"F2": [v.digest(j) for j in range(3 + (step == 11394))]},
    )
    x, flags = raw(step)
    pairs = [
        dict(
            index=i,
            flags=f.tolist(),
            ordered=v.digest([i]),
            likelihood=base64.b64encode(a.tobytes()).decode("ascii"),
        )
        for i, (a, f) in enumerate(zip(x, flags))
    ]
    lines = [
        f"{write(folder/name,item)}  {name}\n"
        for name, item in zip(
            ["bind.json"] + ["pair-%02d.json" % j for j in range(36)],
            [header, *pairs],
            strict=True,
        )
    ]
    receipt = hashlib.sha256("".join(lines).encode()).hexdigest()
    report = root / (str(step) + ".json")
    summaries, blocks = endpoint(x, flags)
    pin = write(
        report,
        dict(
            receipt=receipt,
            binding=header,
            results=with_repeats(summaries),
            ordered=v.digest([r["ordered"] for r in pairs]),
        ),
    )
    return (folder, report, pin, receipt), blocks, summaries["zero_control"]


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=Path(__file__).parent)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.a, cls.x, cls.z = archive(cls.root, 10882)
        cls.b, cls.y, cls.w = archive(cls.root, 11394)

    def test_synthetic_replay(self):
        verified = v.audit(*self.a)
        self.assertTrue(verified["native_both_positive"])
        signs = table(self.x)["all"]
        expected = dict(
            live_length=1,
            live_identity=3,
            live_feedback_identity=1,
            live_feedback_length=1,
            off_feedback_identity=-2,
            linear=2,
            pointer_identity=1,
            pointer_length=0,
            zero=0,
        )
        self.assertEqual(len(signs), 30)
        for k, val in expected.items():
            self.assertEqual(signs[k]["ci95"], [val, val])

    def test_strata_and_interpolation(self):
        arr = np.broadcast_to(np.arange(36.0)[:, None, None, None], (36, 2, 8, 32))
        result = table({"v": arr})["first"]["v"]
        self.assertEqual(result["by_domain"], {"en": 1.0, "math": 19.0})
        rng = np.random.default_rng(42)
        means = (
            rng.integers(3, size=(10000, 3)).sum(1)
            + rng.integers(3, 36, size=(10000, 33)).sum(1)
        ) / 36
        np.testing.assert_allclose(result["ci95"], np.quantile(means, [0.025, 0.975]))
        self.assertEqual(result["mean"], 17.5)

    def test_change(self):
        delta = difference(self.x, self.y, [self.z, self.w])
        path = self.root / "change.json"
        pin = write(
            path,
            dict(
                version="source-131-change-v1",
                steps=[10882, 11394],
                split="training",
                reports=[self.a[2], self.b[2]],
                ordered_agree=True,
                implementation=v.TRAJECTORY,
                results=with_repeats(delta),
            ),
        )
        result = v.trajectory(self.a, self.b, path, pin)
        self.assertTrue(result["trajectory_verified"] and result["ordered_agree"])
        change = result["change"]
        self.assertAlmostEqual(change["all"]["live_identity"]["mean"], 7 / 192)
        self.assertEqual(
            change["first"]["live_identity"]["by_domain"], {"en": 3.0, "math": 1.0}
        )
        self.assertEqual(change["later"]["live_identity"]["mean"], 0.0)

    def test_bad_data(self):
        folder, report, pin, receipt = self.a
        item = json.loads((folder / "pair-00.json").read_bytes())
        for patch in (
            dict(index=True),
            dict(index=1),
            dict(flags=np.zeros((2, 7, 8)).tolist()),
            dict(ordered=""),
            dict(likelihood="bad"),
        ):
            with self.assertRaises(ValueError):
                v.record(dict(item, **patch), 0)
        for value in (np.nan, -1.0, np.inf):
            a = np.full(9216, value, dtype="<f4")
            with self.assertRaises(ValueError):
                v.record(dict(item, likelihood=base64.b64encode(a).decode()), 0)
        for bad, seal in (("0" * 64, receipt), (pin, "0" * 64)):
            with self.assertRaises(ValueError):
                v.audit(folder, report, bad, seal)
        path = folder / "pair-35.json"
        raw_bytes = path.read_bytes()
        try:
            path.write_bytes(raw_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "chain"):
                v.audit(*self.a)
        finally:
            path.write_bytes(raw_bytes)

    def test_reject_stale_estimate_and_binding(self):
        folder, report, _, receipt = self.a
        public = json.loads(report.read_bytes())
        for bad in (
            dict(step=11394),
            dict(trained=131072),
            dict(reader="1" * 64),
            dict(arm="H2"),
        ):
            with self.assertRaises(ValueError):
                v.check_header(dict(public["binding"], **bad))
        stale = deepcopy(public)
        stale["results"]["effects"]["later"]["live_feedback_length"]["ci95"][1] += 0.001
        output = self.root / "changed.json"
        with self.assertRaisesRegex(ValueError, "numerical"):
            v.audit(folder, output, write(output, stale), receipt)

    def test_controls_and_routes(self):
        x, flags = raw(10882)
        x[0, 0, 8, 0] += 1
        with self.assertRaisesRegex(ValueError, "unchanged"):
            endpoint(x, flags)
        flags[0, 0, 0, 0] = True
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            endpoint(x, flags)
        flags[0, 0, 2, 0] = True
        flags[0, 0, 6, 0] = True
        x[0, 0, 17, 0, 0] += 2
        result, _ = endpoint(x, flags)
        self.assertFalse(result["linear_interpretable"])
        self.assertEqual(
            result["zero_control"],
            dict(
                exact=False,
                max_abs=2.0,
                targets_different=1,
                blocks_with_changed_input=1,
            ),
        )
        self.assertEqual(
            result["routes"]["original"]["exchanged"]["means"]["live_address_original"],
            1.0,
        )
