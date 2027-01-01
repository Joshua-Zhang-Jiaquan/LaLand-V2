"""Complete private folder semantics using synthetic positive and negative reports."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from generated_device import entry, bundle
from generated_device.tests.test_verify_result import fixture, pin


class Bundle(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()
        (self.d / "worker.log").touch(mode=0o600)
        self.raw = fixture()
        trial = self.write("spec", entry.spec())
        review = self.write(
            "review",
            dict(
                version="generated-d2-v1",
                billing=pin("funding"),
                account=pin("actual"),
                trial=trial,
                release=pin("code"),
                before=0,
                qr7=32,
                closed={
                    a: {key: pin(a + key) for key in ("checkpoint", "chain", "closure")}
                    for a in entry.ARMS
                },
            ),
        )
        self.pin = self.write(
            "manifest",
            dict(
                commit=pin("commit"),
                phase="diagnose",
                name=entry.RID + "/001",
                spec=trial,
                review=review,
                release=pin("code"),
                before=0,
                created=10**8,
                inputs={},
            ),
        )
        self.write("entered", dict(manifest=self.pin, started_ns=10**18 - 2))
        self.finish()
        self.emit()

    def write(self, key, value):
        p = self.d / (key + ".json")
        p.unlink(missing_ok=True)
        entry.record(p, value)
        return entry.raw(p)

    def finish(self, status=0, end=10**18 + 21 * 10**9):
        self.write(
            "exit",
            dict(manifest=self.pin, status=status, entered_ns=10**18 - 2, ended_ns=end),
        )

    def emit(self):
        self.write("report", self.raw)
        self.write("summary", bundle.validate(self.raw))
        for i, (name, targets) in enumerate(
            zip(
                ("n1", "n2", "nr", "c1", "c2", "cr"),
                ((), (), ("n2",), ("n1",), ("n2",), ("n2", "c2")),
                strict=True,
            ),
            1,
        ):
            self.write(
                f"event-{i}",
                dict(
                    manifest=self.pin,
                    event=name,
                    objective=self.raw["updates"][name]["metrics"]["objective"],
                    paired={
                        z: self.raw["comparisons"][name + "_vs_" + z] for z in targets
                    },
                    peaks=self.raw["instrumented"][i - 1]["peaks"],
                ),
            )

    def test_reproducible(self):
        report, pin1 = bundle.replay(self.d, self.pin)
        self.assertTrue(report["passed"])
        self.assertEqual(bundle.replay(self.d, self.pin, pin1), (report, pin1))
        for args in [(self.pin, pin("change")), (pin("manifest"), pin1)]:
            with self.assertRaises(ValueError):
                bundle.replay(self.d, *args)

    def test_failure_retained(self):
        self.raw["updates"]["nr"]["local"][6]["sha256"] = pin("different")
        d = dict(exact=False, passed=False, max_abs=0.03, max_fraction=1.3)
        self.raw["comparisons"]["nr_vs_n2"].update(d, tensors=d.copy())
        self.raw.update(passed=False, exact=False)
        self.emit()
        result, _ = bundle.replay(self.d, self.pin)
        self.assertFalse(result["passed"] or result["exact"])

    def test_exit(self):
        for status, end in (
            (1, 10**18 + 21 * 10**9),
            (0, 10**18 + 1801 * 10**9),
            (0, 10**18 + 20 * 10**9),
            (False, 10**18 + 21 * 10**9),
        ):
            self.finish(status, end)
            with self.assertRaises(ValueError):
                bundle.replay(self.d, self.pin)

    def test_changed_event_or_summary(self):
        for name in ["event-1", "event-4", "event-6", "summary"]:
            with self.subTest(name=name):
                self.write(name, {"fake": True})
                with self.assertRaises(ValueError):
                    bundle.replay(self.d, self.pin)
                self.emit()

    def test_redirect(self):
        p = self.d / "summary.json"
        p.unlink()
        p.symlink_to(self.d / "event-1.json")
        with self.assertRaises(ValueError):
            bundle.replay(self.d, self.pin)

    def test_extra_file(self):
        (self.d / "unexpected").touch()
        with self.assertRaises(ValueError):
            bundle.replay(self.d, self.pin)

    def test_duplicate_json_key(self):
        p = self.d / "summary.json"
        p.write_bytes(b'{"passed":true,' + p.read_bytes()[1:])
        with self.assertRaises(ValueError):
            bundle.replay(self.d, self.pin)

    def test_unsafe_permissions(self):
        (self.d / "report.json").chmod(0o644)
        with self.assertRaises(ValueError):
            bundle.replay(self.d, self.pin)
