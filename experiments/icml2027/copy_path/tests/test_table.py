"""Generated aggregate records. Import the standalone table without the ML package."""

from copy import deepcopy
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

spec = spec_from_file_location("copy_table", Path(__file__).parents[1] / "table.py")
t = module_from_spec(spec)
spec.loader.exec_module(t)


def raw(obj):
    return json.dumps(obj, sort_keys=True).encode()


def pin(obj):
    return sha256(raw(obj)).hexdigest()


def level(x):
    return dict(mean=x, ci95=[x, x], by_domain=dict(english=x, chinese=x))


def fixture(stage, gain=1 / 1024, miss=()):
    common = dict(
        step=stage,
        seed=42,
        pairs=20,
        targets=10240,
        select=False,
        arm="F2",
        split="development",
        population="constructed",
        archive=pin("archive"),
        numpy="1.26.4",
    )
    levels = {"keyed": level(3.0)}
    effects = {}
    for k in t.CONTROLS:
        delta = 0.0 if k in miss else gain
        levels[k] = level(3.0 + delta)
        sign, negative = int(delta > t.EPS), int(delta < -t.EPS)
        effects[k] = dict(
            **level(delta),
            band95=[delta, delta],
            better=20 * sign,
            worse=20 * negative,
            tied=20 * (1 - sign - negative),
            median=delta,
            excluded=3 * sign,
            trimmed=delta,
        )
    sections = {
        s: dict(levels=deepcopy(levels), contrasts=deepcopy(effects), radius=0.0)
        for s in t.SLOTS
    }
    parent_paths = {"short.local": levels["near"], "short.full": levels["full"]}
    labels = {"all": 2, "english": 1, "chinese": 1}
    counts = {
        d: dict(
            any_remote=80 * n,
            true_remote=40 * n,
            changed_buffer=40 * n,
            changed_local=80 * n,
        )
        for d, n in labels.items()
    }
    activity = {
        d: dict(
            match=160 * n,
            inherited=60 * n,
            remote_inherited=32 * n,
            correct_remote_inherited=20 * n,
            different_distribution=50 * n,
        )
        for d, n in labels.items()
    }
    outcomes = {s: dict(paths=deepcopy(parent_paths)) for s in t.SLOTS}
    parent = dict(common, results=dict(outcomes=outcomes, counts=counts))
    wins = [k for k in t.CONTROLS if k not in miss and gain > 0]
    data = dict(
        common,
        version="copy-path-v1",
        design=t.PLAN,
        implementation=t.implementation(),
        parent=pin(parent),
        source=None if stage == 11650 else pin("remote"),
        width=t.STAGES[stage][0],
        results=sections,
        activity=activity,
        max_error=1e-14,
        max_prefix=dict.fromkeys(t.PATHS[2:], 0.0),
        bootstrap=dict(seed=42, draws=10000, clusters=20, per_language=10),
        criteria=dict(
            positive_lower=wins,
            existing={"near", "full"} <= set(wins),
            position={"fixed", "scalar"} <= set(wins),
            distance={"local", "buffer", "exchange"} <= set(wins),
            all_seven=len(wins) == 7,
        ),
    )
    data["max_prefix"]["keyed"] = max(0.0, -256 * gain)
    return data, parent


class Table(TestCase):
    def setUp(self):
        self.data, self.parent = fixture(11650)
        self.path = Path("generated.json")
        self.enterContext(
            patch.object(t.evidence, "payload", new=lambda p: raw(self.data))
        )
        self.old = self.enterContext(patch.object(t.evidence, "verify"))
        self.final = Mock()
        self.load = self.enterContext(
            patch.object(t, "run_path", return_value={"verify": self.final})
        )
        self.enterContext(
            patch.object(
                t,
                "file_hash",
                new=lambda path: (
                    t.evidence.file_hash(path)
                    if path.name == "DESIGN.md"
                    else pin(self.parent)
                ),
            )
        )

    def audit(self, expected=None):
        self.old.return_value = self.parent, True
        self.final.return_value = self.parent
        return t.render(self.path, expected or pin(self.data))

    def test_both_parent_verifiers_and_render(self):
        doc = self.audit()
        self.old.assert_called_once_with(
            t.ROOT / "short_report_262/trained-11650.json",
            pin(self.parent),
            publication=True,
        )
        self.load.assert_not_called()
        self.assertIn("Exploratory", doc)
        self.assertIn("131,073", doc)
        self.assertIn("9,920 later positions", doc)
        for label in t.LABEL.values():
            self.assertIn(label, doc)
        self.data, self.parent = fixture(11778, miss=("scalar", "exchange"))
        doc = self.audit()
        self.final.assert_called_once_with(
            t.ROOT / "short_endpoint/trained-11778.json",
            pin(self.parent),
            pin("remote"),
        )
        self.assertIn("Primary", doc)
        self.assertIn("265,985", doc)
        self.assertIn("Unkeyed", doc)
        self.assertIn("All seven controls | No", doc)
        self.assertNotIn(str(t.ROOT), doc)

    def test_exact_threshold_and_tie_tolerance(self):
        self.data, self.parent = fixture(11778, gain=0.0)
        self.assertIn("All seven controls | No", self.audit())
        self.data, self.parent = fixture(11778, gain=2**-41)
        doc = self.audit()
        self.assertIn("0 / 0 / 20", doc)
        self.assertIn("All seven controls | Yes", doc)
        for k in ("existing", "position", "distance", "all_seven", "positive_lower"):
            with (
                self.subTest(k=k),
                patch.dict(self.data["criteria"], {k: False}),
                self.assertRaises(ValueError),
            ):
                self.audit()

    def test_negative_results_must_respect_prefix_bound(self):
        self.data, self.parent = fixture(11650, gain=-1 / 1024)
        doc = self.audit()
        self.assertIn("0 / 20 / 0", doc)
        self.assertIn("All seven controls | No", doc)
        self.data["max_prefix"]["keyed"] = 0.0
        with self.assertRaises(ValueError):
            self.audit()

    def test_custody(self):
        with self.assertRaises(ValueError):
            self.audit(pin("wrong bytes"))
        for k, bad in (
            ("step", 11650.0),
            ("source", pin("extra")),
            ("parent", pin("fake")),
            ("numpy", "other"),
            ("archive", pin("other")),
            ("implementation", pin("drift")),
            ("seed", True),
            ("select", 0),
            ("population", "unregistered"),
            ("targets", 10239),
            ("extra", []),
            ("design", pin("changed")),
            ("width", 524288),
        ):
            with (
                self.subTest(k=k),
                patch.dict(self.data, {k: bad}),
                self.assertRaises(ValueError),
            ):
                self.audit()
        self.data, self.parent = fixture(11778)
        self.data["source"] = None
        with self.assertRaises(ValueError):
            self.audit()

    def test_corrupt_intervals_counts_and_directions(self):
        data = self.data
        part = data["results"]["first"]
        effect = part["contrasts"]["local"]
        for where, key, bad in (
            (data["bootstrap"], "draws", 10000.0),
            (data, "max_error", 2e-10),
            (data, "max_error", float("nan")),
            (data["max_prefix"], "buffer", 0.8),
            (data["max_prefix"], "keyed", True),
            (data["activity"]["all"], "match", 5000),
            (data["activity"]["english"], "correct_remote_inherited", True),
            (part, "radius", -0.01),
            (part["contrasts"], "extra", effect),
            (part["levels"]["near"], "ci95", [3.0, 4.0]),
            (
                part["levels"]["full"],
                "by_domain",
                dict(english=3.0, chinese=3.001953125),
            ),
            (effect, "better", 20.0),
            (effect, "tied", 1),
            (effect, "median", -0.5),
            (effect, "excluded", 2),
            (effect, "trimmed", -5.0),
            (effect, "mean", float("inf")),
            (effect, "ci95", [1.0, 2.0]),
            (effect, "band95", [0.0, 0.0]),
            (effect, "ci95", [1.0, -1.0]),
        ):
            with (
                self.subTest(key=key),
                patch.dict(where, {key: bad}),
                self.assertRaises(ValueError),
            ):
                self.audit()
        del part["contrasts"]["exchange"]
        with self.assertRaises(ValueError):
            self.audit()

    def test_reconstructed_slots_and_support(self):
        part = self.data["results"]["later"]
        part["levels"]["scalar"] = level(3.0)
        missing, _ = fixture(11650, gain=0.0)
        part["contrasts"]["scalar"] = missing["results"]["later"]["contrasts"]["scalar"]
        with self.assertRaisesRegex(ValueError, "slot reconstruction"):
            self.audit()
        for key, bad in (
            ("remote_inherited", 41),
            ("inherited", 31),
            ("correct_remote_inherited", 33),
            ("different_distribution", 160),
            ("match", 79),
        ):
            self.data, self.parent = fixture(11650)
            for name, d in self.data["activity"].items():
                d[key] = bad * (2 if name == "all" else 1)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.audit()
