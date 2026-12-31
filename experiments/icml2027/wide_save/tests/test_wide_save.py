"""Generated JSON and opaque payloads only."""

from contextlib import redirect_stderr
from copy import deepcopy
from hashlib import sha256
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import boundary_snapshot as b
from restart_audit import digest, file_hash
from width_checks.tests.test_width import Fixture, PACKETS, encode
import wide_save as w
from wide_save import _text as t


def rows(span, count):
    result = []
    for domain in t._DOMAINS if count == 64 else t._DOMAINS[:2]:
        for i in range(count):
            result.append(
                dict(
                    domain=domain,
                    id=i,
                    span=span,
                    source=digest([span, domain, i]),
                    suffix=digest([domain, i]),
                    tokens=256,
                    bytes=320,
                )
            )
    return result


def packet(cap, hours, profile):
    plain = rows(16384, 64)
    metrics = dict(short_minus_full_nll=0.1)
    for length, nll in (("short", 3.2), ("long", 3.1)):
        score = dict(nll=nll, first=2.4, accuracy=0.25, first_accuracy=0.5, background=0.6)
        for row in plain:
            row[length] = score.copy()
        metrics[length] = dict(
            score, perplexity=math.exp(nll), bits_per_byte=nll * 256 / (320 * math.log(2))
        )
    extra = rows(cap, 20) if profile else []
    trials = [dict(r, **dict.fromkeys(t._TRIALS, 1), gap=60000) for r in extra]
    return dict(
        t._IDENTITY,
        span=cap,
        hours=hours,
        rows=plain,
        metrics=metrics,
        domains={d: deepcopy(metrics) for d in t._DOMAINS},
        causal=3.1,
        first=2.4,
        retrieve=profile,
        constructed=extra,
        trials=trials,
    )


def reference(panel):
    def group(fields):
        return digest([[r[k] for k in fields.split()] for r in panel])

    return dict(
        cases=group("domain id span source suffix tokens bytes"),
        targets=group("domain id suffix tokens bytes"),
    )


def synthetic_profile(root, arm, step):
    stage = 2 if step < 11394 else 3
    f = Fixture(root / "results", stage=stage, arm=arm)
    begin, at, n = f.start, f.stop, f.n
    for item in (f.before, f.after):
        item["inventory"] = b.INVENTORY
    f.flush()
    f.write(f"dev-{at}", packet(n, f.after["hours"], True))
    names = dict(
        previous=f"step-{begin:06d}",
        current=f"step-{at:06d}",
        development=f"dev-{at}",
        profile=f"profile-{n}",
        replay=f"replay-{n}",
    )
    impl = digest([file_hash(Path(x.__file__)) for x in (b, b.measure, b.cost)])
    receipt = dict(
        version="cycle-four-checkpoint-v1",
        arm=arm,
        seed=42,
        step=at,
        previous=begin,
        width=n,
        positions=f.after["tokens"],
        checkpoint=f.after["sha256"],
        previous_checkpoint=f.before["sha256"],
        bytes=14,
        sidecars={key: file_hash(f.out / (name + ".json")) for key, name in names.items()},
        updates_sha256=sha256(b"".join(encode(r) + b"\n" for r in f.rows.values())).hexdigest(),
        sensor_windows=digest("synthetic"),
        interval=b.stats(list(f.rows.values()), begin, at),
        sensor_intervals=119,
        periodic=dict(
            snapshots=1000,
            mean_busy=0.7,
            mean_fraction=0.85,
            mean_used_gib=70.0,
            peak_used_gib=71.0,
            mean_watts=500,
        ),
        development_nll=3.1,
        reported_gate=None,
        cumulative_trainer_gpu_hours=f.after["hours"],
        cumulative_optimizer_gpu_hours=50,
        protocol=b.PROTOCOL,
        implementation=impl,
    )
    (root / f"{arm}-{at}.json").write_bytes(encode(receipt))
    with (f.out / "training.jsonl").open("ab") as log:
        for i in range(at + 1, step + 1):
            row = dict(
                f.rows[at - 1],
                step=i,
                tokens=b.positions(i),
                hours=f.after["hours"] + (i - at) * 0.01,
            )
            if i % 128 == 0:
                row.update(dev=3.1, dev_metric="causal")
            log.write(encode(row) + b"\n")
        log.write(b'{"unfinished_later_update"')
    binary = f.out / f"step-{step:06d}.pt"
    binary.write_bytes(b"synthetic")
    f.meta = dict(
        f.after,
        step=step,
        tokens=row["tokens"],
        hours=row["hours"],
        sha256=file_hash(binary),
        data=dict(v for j, v in PACKETS.items() if j <= step),
    )
    f.write(binary.stem, f.meta)
    f.write(f"dev-{step}", packet(n, row["hours"], False))
    return f


class Verify(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "results").mkdir()
        source = self.root / "baseline.json"
        source.write_bytes(
            encode(
                dict(
                    results=dict(
                        ordinary=reference(rows(16384, 64)), constructed=reference(rows(131072, 20))
                    )
                )
            )
        )
        self.enterContext(patch.object(t, "_BASE", source))
        self.enterContext(patch.object(t, "_BASE_SHA", file_hash(source)))
        self.enterContext(patch.object(w, "_PUBLIC", self.root))

    def test_six_saves(self):
        for arm, step, tokens in (
            ("F1", 11008, 7043015680),
            ("F2", 11136, 7311451136),
            ("H1", 11264, 7579886592),
            ("H2", 11392, 7848322048),
            ("F2", 11520, 8380998656),
            ("H2", 11648, 8917869568),
        ):
            with self.subTest(arm=arm, step=step):
                f = synthetic_profile(self.root, arm, step)
                obj = w.inspect(self.root, arm, step)
                self.assertEqual(
                    obj,
                    dict(
                        arm=arm,
                        step=step,
                        size=9,
                        positions=tokens,
                        nll=3.1,
                        sha256=sha256(b"synthetic").hexdigest(),
                        sidecar=file_hash(f.out / f"step-{step:06d}.json"),
                        dev=file_hash(f.out / f"dev-{step}.json"),
                    ),
                )

    def test_scope(self):
        for arm, step in (
            ("F3", 11008),
            ("F1", 11002),
            ("F2", 11514),
            ("H2", 11650),
            ("H1", 11008.0),
        ):
            with self.assertRaises(ValueError):
                w.inspect(self.root, arm, step)

    def test_rotation(self):
        f = synthetic_profile(self.root, "F2", 11520)
        obj = w.inspect(self.root, "F2", 11520)
        path = f.out / "step-011520.pt"
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            w.inspect(self.root, "F2", 11520, obj)
        path.unlink()
        for prior in (None, dict(obj, size=True), dict(obj, dev="f" * 64), dict(obj, step=11520.0)):
            with self.assertRaises(ValueError), redirect_stderr(io.StringIO()):
                w.inspect(self.root, "F2", 11520, prior)
        with redirect_stderr(io.StringIO()) as log:
            self.assertEqual(w.inspect(self.root, "F2", 11520, obj), obj)
        self.assertIn("rotated", log.getvalue())
        path.symlink_to("missing")
        with self.assertRaises(ValueError):
            w.inspect(self.root, "F2", 11520, obj)

    def test_change_during_hash(self):
        f = synthetic_profile(self.root, "H1", 11008)
        original = b.verify_payload

        def race(path, pin):
            size = original(path, pin)
            with (f.out / "dev-11008.json").open("ab") as stream:
                stream.write(b" ")
            return size

        with patch.object(b, "verify_payload", race), self.assertRaisesRegex(ValueError, "during"):
            w.inspect(self.root, "H1", 11008)

    def test_mutated_lineage(self):
        f = synthetic_profile(self.root, "F1", 11136)
        for change in (
            dict(tokens=0),
            dict(replays={}),
            dict(blocked=11136),
            dict(config={}),
            dict(data=dict(f.meta["data"], **{"part-10883": "0" * 64})),
        ):
            f.write("step-011136", dict(f.meta, **change))
            with self.assertRaises(ValueError):
                w.inspect(self.root, "F1", 11136)

    def test_updates_and_receipt(self):
        f = synthetic_profile(self.root, "F1", 11008)
        p = f.out / "training.jsonl"
        data = p.read_bytes().splitlines(keepends=True)
        for step, changes in (
            (10900, dict(grad=0)),
            (11004, dict(step=11005)),
            (11006, dict(width=65536)),
            (11008, dict(dev=3.0)),
            (11008, dict(dev_metric="denoise")),
        ):
            lines = data.copy()
            lines[step - 1] = encode(dict(w._parse(lines[step - 1]), **changes)) + b"\n"
            p.write_bytes(b"".join(lines))
            with self.assertRaises(ValueError):
                w.inspect(self.root, "F1", 11008)
        p.write_bytes(b"".join(data))
        with (f.out / "dev-11002.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaises(ValueError):
            w.inspect(self.root, "F1", 11008)

    def test_development(self):
        a = packet(131072, 1, True)
        r = packet(131072, 2, False)
        self.assertIsNone(w.text(r, a))
        for change in (
            lambda v: v.update(span=262144),
            lambda v: v.update(retrieve=True),
            lambda v: v["rows"][2].update(span=131072),
            lambda v: v["rows"][0]["short"].update(background=float("nan")),
            lambda v: v["domains"]["qa"]["long"].update(bits_per_byte=1.0),
            lambda v: v["metrics"].update(short_minus_full_nll=-0.1),
            lambda v: v["rows"].reverse(),
        ):
            x = deepcopy(r)
            change(x)
            with self.assertRaises(ValueError):
                w.text(x, a)
        for k in ("trials", "constructed"):
            with self.assertRaises(ValueError):
                w.text(r, dict(a, **{k: []}))
        for x in (a, r):
            x["rows"][0]["source"] = "0" * 64
        with self.assertRaises(ValueError):
            w.text(r, a)
