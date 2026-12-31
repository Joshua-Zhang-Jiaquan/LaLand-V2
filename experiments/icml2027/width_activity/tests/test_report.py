"""Use generated profile and sensor fixtures to exercise the public table renderer."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import width_activity as activity
from width_activity import report as md
from width_activity.tests.test_comparison import generated, save


class Tables(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.folder = root / "width_activity/evidence"
        for d in (cls.folder, root / "activity_phase", root / "width_checks"):
            d.mkdir(parents=True)
        records = {}
        cls.packets = {}
        for stage in activity.STAGES[1:4]:
            path = root / str(stage.width)
            receipt, out, ledger = generated(path, stage)
            profile_path = out / f"profile-{stage.width}.json"
            profile = json.loads(profile_path.read_bytes())
            raw = json.dumps(profile, indent=2, sort_keys=True).encode()
            profile_path.write_bytes(raw)
            receipt["sidecars"]["profile"] = sha256(raw).hexdigest()
            records["F2", receipt["step"]] = receipt
            if stage == activity.BASE:
                _, intervals, spans, clock, _ = activity._records(out, "F2", stage, receipt)
                samples, _, monitor, _ = activity._observe(ledger, spans, intervals, receipt)
                history = dict(
                    clock=clock, monitor=monitor, **activity.audit.paired(spans, samples)
                )
                old = save(
                    root / "activity_phase/summary.json",
                    {"stages": {"65536": {"arms": {"F2": history}}}},
                )
                prior = save(
                    root / "width_checks/profile-8954.json",
                    {"readers": {"F2": {"profile": profile}}},
                )
                for module in (md, activity):
                    patch = mock.patch.multiple(
                        module, HERE=cls.folder.parent, PRIOR=prior, OLD=old
                    )
                    patch.start()
                    cls.addClassCleanup(patch.stop)
                base = activity._one(path, "F2", stage, receipt)
            else:
                with mock.patch.object(activity.public, "report", return_value=records):
                    analyze = activity._one

                    def one(snapshot, arm, s, record):
                        return base if s == activity.BASE else analyze(snapshot, arm, s, record)

                    with mock.patch.object(activity, "_one", one):
                        cls.packets[stage.width] = activity.compare(path, "F2", stage.width)
        cls.records = records

    def setUp(self):
        self.paths = {w: self.folder / f"F2-{w}.json" for w in self.packets}
        patch = mock.patch.object(md.public, "report", return_value=deepcopy(self.records))
        self.public = patch.start().return_value
        self.addCleanup(patch.stop)
        self.addCleanup(self.clear)

    def clear(self):
        for p in self.folder.iterdir():
            p.unlink()

    def test_partial_arrivals_render_in_order(self):
        self.assertIn("pending", md.table(md.report()))
        save(self.paths[262144], self.packets[262144])
        self.assertIn("131,072 (F1, F2, H1, H2)", md.table(md.report()))
        save(self.paths[131072], self.packets[131072])
        result = md.report()
        text = md.table(result)
        self.assertEqual(text, md.table(dict(reversed(list(result.items())))))
        self.assertEqual(text.count("../boundary_snapshot/evidence/F2-8954.json"), 1)
        self.assertLess(text.index("F2-11002.json"), text.index("F2-11514.json"))
        self.assertIn("[F2](evidence/F2-131072.json)", text)
        self.assertIn("131,072 (F1, H1, H2)", text)
        self.assertIn("| 99/99 | 396 | 90.00% | 33.50% | +56.50", text)
        self.assertIn("| 2.000× | 8.88 [9.75] | 235.0 | 7.17 |", text)
        for part in text.split("## ")[1:]:
            columns = [line.count("|") for line in part.splitlines() if line.startswith("|")]
            self.assertEqual(len(set(columns)), 1)
        self.assertNotIn("hidden", text)
        self.assertNotIn("passed", text.lower())

    def test_empty_folder(self):
        text = md.table(md.report())
        self.assertIn("pending", text)
        self.assertNotIn("evidence/", text)
        self.assertNotIn("Positions/s", text)

    def test_no_unverified_receipt(self):
        save(self.paths[131072], self.packets[131072])
        del self.public["F2", 11002]
        with self.assertRaisesRegex(ValueError, "missing boundary"):
            md.report()

    def test_disagreeing_baselines(self):
        save(self.paths[131072], self.packets[131072])
        changed = deepcopy(self.packets[262144])
        changed["baseline"]["sensor_digest"] = "3" * 64
        save(self.paths[262144], changed)
        with self.assertRaisesRegex(ValueError, "inconsistent reader baseline"):
            md.report()

    def test_changed_comparison(self):
        for keys, value in [
            (("implementation",), "4" * 64),
            (("arm",), "H2"),
            (("wider", "profile", "training_throughput"), 1),
            (("wider", "boundary_digest"), "5" * 64),
            (("wider", "coverage", "observed"), 98),
            (("wider", "per_card", 0, "mean_used_gib"), 9),
            (("wider", "per_card", 0, "peak_used_gib"), 10),
            (("wider", "monitor", "crossing_snapshots"), 1),
            (("wider", "equal_update", "periodic_busy_pct"), 31),
            (("wider", md.GAP_PP, "ci95"), [40, 21]),
            (("wider_minus_baseline", md.ENERGY), 35),
            (("positions_per_second_ratio",), 4),
        ]:
            packet = deepcopy(self.packets[131072])
            target = packet
            for k in keys[:-1]:
                target = target[k]
            target[keys[-1]] = value
            save(self.paths[131072], packet)
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                md.report()

    def test_wrong_filename(self):
        save(self.folder / "f2-131072.json", self.packets[131072])
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            md.report()
