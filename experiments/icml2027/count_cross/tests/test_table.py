"""Generated aggregates with identical pair values inside each stratum."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from count_cross import table
from restart_audit import file_hash


def leaf(en, maths):
    mean = (en + 11 * maths) / 12
    positive = 3 * (en > 1e-12) + 33 * (maths > 1e-12)
    negative = 3 * (en < -1e-12) + 33 * (maths < -1e-12)
    return dict(
        mean=mean,
        ci95=[mean, mean],
        by_domain=dict(en=en, math=maths),
        positive=positive,
        negative=negative,
        ties=36 - positive - negative,
    )


def scores(stage, region, mode, domain):
    # Exchange penalties and factorial effects have distinct magnitudes.
    scale = {"earlier": 1.0, "primary": 3.0, "change": 2.0}[stage]
    slots = {"first": 2.0, "later": 1.0, "all": 33 / 32}[region]
    f = 0.0 if stage == "change" else 5.0
    d = scale * slots * (1 if mode == "live" else -1) * (1 if domain == "math" else -1) / 64
    x, c, h = f - 2 * d, f + d, f - 4 * d
    cells = dict(
        full=f,
        half=h,
        count=c,
        full_exchanged=f + 4 * d,
        half_exchanged=h + 1.75 * d,
        count_exchanged=c - 0.25 * d,
    )
    new = dict(
        **cells,
        cross=x,
        cross_exchanged=x + 1.25 * d,
        count_full=2 * d,
        count_half=5 * d,
        decay_full=-d,
        decay_reduced=2 * d,
        interaction=3 * d,
        identity=1.25 * d,
        identity_half=1.75 * d,
        identity_gain=0.5 * d,
    )
    old = dict(
        **cells,
        state_only=-d,
        vs_count=5 * d,
        vs_full=4 * d,
        identity=1.75 * d,
        full_identity=4 * d,
        count_identity=-0.25 * d,
    )
    return new, old


def synthetic():
    current, previous = {}, {}
    for stage in ("earlier", "primary", "change"):
        for part in ("first", "later", "all"):
            for mode in ("live", "off"):
                english = scores(stage, part, mode, "en")
                maths = scores(stage, part, mode, "math")
                for target, en, ma in zip((current, previous), english, maths, strict=True):
                    row = target.setdefault(stage, {}).setdefault(part, {})
                    for key in en:
                        row[f"{mode}.{key}"] = leaf(en[key], ma[key])
    current["criteria"] = dict(interaction=True, count_only=True, half_at_both=False)
    return current, previous


class PublicSummary(TestCase):
    def setUp(self):
        self.new, self.old = synthetic()

    def test_both_directions_and_strict_zero(self):
        flags = table.arithmetic(self.new, self.old)
        self.assertEqual(flags, self.new["criteria"])
        for key, flag in (("interaction", "interaction"), ("count_full", "count_only")):
            result = deepcopy(self.new)
            result["primary"]["all"]["live." + key]["ci95"][0] = 0.0
            with self.assertRaisesRegex(ValueError, "decision"):
                table.arithmetic(result, self.old)
            result["criteria"][flag] = False
            self.assertFalse(table.arithmetic(result, self.old)[flag])
        self.new["criteria"]["half_at_both"] = 0
        with self.assertRaises(ValueError):
            table.arithmetic(self.new, self.old)

    def test_algebra_and_order(self):
        for stage, part, key in (
            ("primary", "all", "live.interaction"),
            ("change", "later", "off.identity_gain"),
            ("earlier", "first", "live.cross"),
            ("primary", "first", "off.cross_exchanged"),
            ("change", "all", "live.decay_reduced"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                results = deepcopy(self.new)
                item = results[stage][part][key]
                item["mean"] += 0.01
                item["by_domain"]["en"] += 0.12
                table.arithmetic(results, self.old)
        # Swap entire coherent slices together with the old anchors.
        for panel in (self.old, self.new):
            panel["earlier"]["first"], panel["earlier"]["later"] = (
                panel["earlier"]["later"],
                panel["earlier"]["first"],
            )
        with self.assertRaises(ValueError):
            table.arithmetic(self.new, self.old)

    def test_anchors_cover_changed_limits_and_signs(self):
        for key in (
            "off.full",
            "off.half_exchanged",
            "live.count_exchanged",
            "live.vs_count",
            "off.state_only",
            "live.identity",
            "off.full_identity",
        ):
            old = deepcopy(self.old)
            row = old["change"]["first"][key]
            if key.endswith("full_identity"):
                row["mean"] += 0.1
            elif key.endswith("identity"):
                row["positive"] -= 1
                row["ties"] += 1
            else:
                row["ci95"][1] += 0.001
            with self.subTest(key=key), self.assertRaises(ValueError):
                table.arithmetic(self.new, old)

    def test_schema_signs_and_intervals(self):
        for mutation in (
            dict(mean=True),
            dict(mean=float("inf")),
            dict(ci95=[2.0, 1.0]),
            dict(ci95=[float("nan"), 3.0]),
            dict(ci95=[0.5]),
            dict(positive=36, negative=0),
            dict(positive=True, negative=35),
            dict(positive=-1, negative=37),
            dict(extra=1),
            dict(by_domain=dict(en=0.0, math=0.0)),
        ):
            result = deepcopy(self.new)
            result["primary"]["all"]["live.interaction"].update(mutation)
            with self.subTest(keys=list(mutation)), self.assertRaises(ValueError):
                table.arithmetic(result, self.old)
        del self.new["primary"]["all"]["off.count"]
        with self.assertRaises(ValueError):
            table.arithmetic(self.new, self.old)


class FileAudit(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        here = root / "count_cross"
        here.mkdir()
        self.path = here / "comparison.json"
        self.enterContext(patch.object(table, "HERE", here))
        self.previous = root / "aged_linear" / "comparison.json"
        self.previous.parent.mkdir()
        helper = root / "reader_transfer_131" / "effects.py"
        helper.parent.mkdir()
        helper.write_text("synthetic paired helper")
        results, old = synthetic()
        self.previous.write_text(json.dumps(dict(results=old, code=dict(paired=file_hash(helper)))))
        self.enterContext(patch.object(table, "PREVIOUS", file_hash(self.previous)))
        for name in ("DESIGN.md", *table.SOURCES):
            (here / name).write_text(name)
        self.record = dict(
            version="count-cross-v1",
            primary=11394,
            earlier=10882,
            seed=42,
            arm="F2",
            draws=10000,
            pairs=36,
            domains=dict(en=3, math=33),
            targets=18432,
            split="scheduled_training",
            eligible_for_selection=False,
            previous=table.PREVIOUS,
            design=file_hash(here / "DESIGN.md"),
            code={k: file_hash(here / k) for k in table.SOURCES},
            endpoints={"10882": {"fixture": "opaque"}, "11394": {}},
            results=results,
        )

    def write(self, **changes):
        self.path.write_text(json.dumps({**self.record, **changes}))
        return file_hash(self.path)

    def test_render_is_case_free(self):
        sha = self.write()
        text = "\n".join(table.render(self.path, sha))
        for phrase in (
            "11,394",
            "10,882",
            "Without copying",
            "Paired change",
            "Block start",
            "Exchange penalty for X",
            "count",
            "18,432",
            sha,
        ):
            self.assertIn(phrase, text)
        self.assertNotIn("opaque", text)
        output = StringIO()
        with redirect_stdout(output):
            table.main(["--sha256", sha])
        self.assertEqual(output.getvalue(), text + "\n")

    def test_header_and_pins(self):
        for change in (
            dict(seed=1),
            dict(eligible_for_selection=0),
            dict(targets=1),
            dict(extra=1),
            dict(previous="0" * 64),
            dict(endpoints={"11394": {}}),
            dict(code={}),
        ):
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                table.audit(self.path, self.write(**change))
        pin = self.write()
        with self.assertRaises(ValueError):
            table.audit(self.path, "0" * 64)
        for file in (self.previous, self.path.parent / "report.py", self.path.parent / "DESIGN.md"):
            saved = file.read_bytes()
            file.write_bytes(saved + b" ")
            with self.subTest(file=file.name), self.assertRaises(ValueError):
                table.audit(self.path, pin)
            file.write_bytes(saved)
        self.path.write_text('{"seed":42,' + self.path.read_text()[1:])
        with self.assertRaisesRegex(ValueError, "duplicate field"):
            table.audit(self.path, file_hash(self.path))
