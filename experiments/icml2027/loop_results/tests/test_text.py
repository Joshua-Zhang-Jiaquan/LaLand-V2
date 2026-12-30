"""Invented review aggregates only. No packet, document or model access."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from loop_results import text


def _point(x):
    return dict(estimate=float(x), ci95=[x - 1 / 128, x + 1 / 128])


def _metric(base, step):
    values = {name: base + i * step for i, name in enumerate(text.ARMS)}
    contrasts = {}
    for name in text.CONTRASTS:
        a, b = name.split("_minus_")
        contrasts[name] = _point(values[a] - values[b])
    return dict(arms={name: _point(x) for name, x in values.items()}, contrasts=contrasts)


def _panel(scale, effect):
    def group(i, n):
        cell = dict(
            documents=n,
            tokens=256 * n,
            loss=_metric((4 + i / 4) * scale, effect * scale),
            first=_metric((2 + i / 2) * scale, scale / 8),
        )
        if scale > 0:
            cell["rms"] = {key: _point((1 + i / 4 + j) * scale) for j, key in enumerate(text.RMS)}
        return cell

    return dict(
        overall=group(1.5, 256),
        domains={d: group(i, 64) for i, d in enumerate(text.DOMAINS)},
    )


def _report(effect=-0.25):
    return dict(
        sources={k: dict(part=k, kind="text") for k in ("4096", "16384")},
        seals={"4096": "a" * 64, "16384": "b" * 64},
        results=dict(
            seed=20261230,
            draws=10000,
            lengths={"4096": _panel(0.5, effect), "16384": _panel(1.0, effect)},
            short_minus_full=_panel(-0.5, effect),
        ),
    )


class TextEvidence(unittest.TestCase):
    def setUp(self):
        self.report = _report()
        pins = {k: text.digest(v) for k, v in self.report["sources"].items()}
        mock = patch.object(text, "SOURCES", pins)
        mock.start()
        self.addCleanup(mock.stop)

    def test_primary_uses_strict_interval_endpoints(self):
        self.assertEqual(text.verify(self.report), "benefit")
        self.assertEqual(text.verify(_report(0.25)), "harm")
        for x in (-1 / 128, 0.0, 1 / 128):
            self.assertEqual(text.verify(_report(x)), "unresolved")

    def test_reject_changes_and_unapproved_fields(self):
        for mutate in (
            lambda r: r["sources"]["4096"].update(part="16384"),
            lambda r: r["seals"].update({"4096": "b" * 64}),
            lambda r: r["results"].update(draws=10000.0),
            lambda r: r["results"].update(rows=[]),
            lambda r: r["results"]["lengths"]["4096"]["domains"].pop("qa"),
        ):
            r = deepcopy(self.report)
            mutate(r)
            with self.assertRaises(ValueError):
                text.verify(r)
        for mutate in (
            lambda g: g.update(tokens=65535),
            lambda g: g["rms"].pop("second_rms"),
            lambda g: g["rms"]["first_rms"].update(estimate=0.5),
            lambda g: g["rms"]["first_rms"].update(ci95=[-1.0, 4.0]),
            lambda g: g["first"]["arms"]["two"].update(ci95=[2.0, 1.0]),
            lambda g: g["first"]["arms"]["one"].update(ci95=[False, 1.0]),
            lambda g: g["first"]["arms"]["one"].update(ci95=[1.0, 500.0]),
            lambda g: g["first"]["arms"]["bypass"].update(estimate=float("nan")),
            lambda g: g["loss"]["contrasts"].pop("one_minus_project"),
            lambda g: g["loss"]["contrasts"]["two_minus_one"].update(estimate=0.25),
            lambda g: g["loss"]["contrasts"]["two_minus_bypass"].update(ids=[]),
        ):
            r = deepcopy(self.report)
            mutate(r["results"]["lengths"]["16384"]["overall"])
            with self.assertRaises(ValueError):
                text.verify(r)
        self.report["results"]["short_minus_full"] = _panel(-0.75, -0.25)
        with self.assertRaises(ValueError):
            text.verify(self.report)

    def test_two_distinct_canonical_reviews_and_manual_public_pin(self):
        raw = text.encode(self.report)
        pin = sha256(raw).hexdigest()
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            a, b = root / "one", root / "two"
            a.write_bytes(raw)
            b.hardlink_to(a)
            with self.assertRaises(ValueError):
                text.export(a, b, pin)
            b.unlink()
            b.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                text.export(a, b, pin)
            a.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                text.export(a, b, sha256(raw + b"\n").hexdigest())
            a.write_bytes(raw)
            b.write_bytes(raw)
            with self.assertRaises(ValueError):
                text.export(a, b, "f" * 64)
            output = text.encode(text.export(a, b, pin))
            self.assertEqual(output, raw)
            with patch.object(text, "SCREENS", root):
                public = root / "s21-loop-text.json"
                public.write_bytes(output)
                self.assertEqual(text.published(pin), self.report)
                public.write_bytes(text.encode(_report(0.25)))
                with self.assertRaises(ValueError):
                    text.published(pin)
