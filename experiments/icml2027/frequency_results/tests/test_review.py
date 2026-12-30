"""Use invented aggregates and a temporary, independently pinned parent."""

from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from frequency_results import review as r


def _point(x, halfwidth):
    return dict(change=x, interval95=[x - halfwidth, x + halfwidth])


def _group(base, docs):
    active = dict(neural=base, original=base + 0.00801, guarded=base, shuffle=base + 0.011)
    idle = base + 0.5

    def measure(means, scale):
        return dict(
            means=means,
            guarded_minus={k: _point(means["guarded"] - means[k], 0.008 / scale) for k in r.BASES},
        )

    return dict(
        tokens=256 * docs,
        active_tokens=32 * docs,
        inactive=idle,
        active=measure(active, 1),
        all=measure({k: (v + 7 * idle) / 8 for k, v in active.items()}, 8),
    )


def _panel():
    lengths, evidence = {}, {}
    for n, base in zip(r.INITIAL, (3.5, 3.0)):
        lengths[n] = dict(
            top={k: dict(hits=1000, wins=0, losses=0, changed=0) for k in r.ARMS},
            max_dense_error=r.INITIAL[n],
            reverts=dict(guarded=4, shuffle=3),
            overall=_group(base, 256),
            domains={d: _group(base, 64) for d in r.DOMAINS},
        )
        evidence[n] = {}
        for name, docs, failed in (("overall", 256, 20), ("first_pair", 2, 15)):
            evidence[n][name] = dict(
                documents=docs,
                failed_blocks=failed,
                excess=0.0,
                native_vs_dense=dict.fromkeys(r.ARMS, r.INITIAL[n]),
                wide_vs_dense=dict.fromkeys(r.ARMS, 1e-15),
                failed_slots=dict.fromkeys(r.ARMS, failed),
            )
    native = dict(
        lengths=lengths,
        draws=10000,
        seed=20261229,
        short_minus_full={a: _point(0.5, 0.012) for a in r.ARMS},
        primary_passed=True,
        consider_generation=True,
    )
    wide = deepcopy(native)
    for v in wide["lengths"].values():
        v["max_dense_error"] = 1e-15
    return dict(
        native=native,
        wide_active=wide,
        precision=evidence,
        intervals_verified=128,
        original_comparison_passed=False,
        primary_passed=True,
        consider_generation=True,
    )


def _parent(native):
    def cells(values):
        return dict(cells={b: dict(estimate=values[a]) for a, b in r.ANCHORS.items()})

    results = {}
    for n, row in native["lengths"].items():
        g = row["overall"]
        results[n] = dict(
            active=cells(g["active"]["means"]),
            full=cells(g["all"]["means"]),
            inactive=cells(dict.fromkeys(r.ANCHORS, g["inactive"])),
            domains={d: cells(x["all"]["means"]) for d, x in row["domains"].items()},
        )
    results["short_minus_full"] = dict(
        cells={b: dict(estimate=0.5, ci95=[0.488, 0.512]) for b in r.ANCHORS.values()}
    )
    return dict(
        runs=dict(protected=dict(source_sha256="b" * 64, receipt="c" * 64)), results=results
    )


class AggregateTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.report = dict(receipt="d" * 64, results=_panel())
        self.parent = _parent(self.report["results"]["native"])
        self._pin()

    def _pin(self):
        buf = r.encode(self.parent)
        (self.root / "shared-text.json").write_bytes(buf)
        value = sha256(buf).hexdigest()
        source = dict(shared_digest=value, shared_source="b" * 64, shared_receipt="c" * 64)
        self.report["source"] = source
        pins = patch.multiple(r, SCREENS=self.root, PARENT=value, SOURCE=r.digest(source))
        pins.start()
        self.addCleanup(pins.stop)

    def test_export_and_published(self):
        self.assertEqual(r.verify(self.report), (True, True))
        raw = r.encode(self.report)
        pin = sha256(raw).hexdigest()
        a, b = self.root / "s17-frequency.json", self.root / "second.json"
        for path in (a, b):
            path.write_bytes(raw)
        with patch.object(sys, "argv", ["review", "--sha256", pin, "--pair", str(a), str(b)]):
            out = io.TextIOWrapper(io.BytesIO())
            with patch.object(sys, "stdout", out):
                r.main()
            self.assertEqual(out.buffer.getvalue(), raw)
        self.assertEqual(r.published(pin), self.report)
        with self.assertRaises(ValueError):
            r.export(a, a, pin)
        with self.assertRaises(ValueError):
            r.published("0" * 64)
        b.write_bytes(raw + b"\n")
        with self.assertRaises(ValueError):
            r.export(a, b, pin)
        a.write_bytes(b.read_bytes())
        with self.assertRaises(ValueError):
            r.published(sha256(a.read_bytes()).hexdigest())

    def test_both_precision_decisions_required_including_threshold_ties(self):
        result = self.report["results"]
        wide = result["wide_active"]
        change = wide["lengths"]["16384"]["overall"]
        for scope in ("active", "all"):
            change[scope]["guarded_minus"]["original"]["interval95"][1] = 0.0
        wide["primary_passed"] = wide["consider_generation"] = False
        with self.assertRaises(ValueError):
            r.verify(self.report)
        result["primary_passed"] = result["consider_generation"] = False
        self.assertEqual(r.verify(self.report), (False, False))

    def test_generation_requires_hits_at_both_lengths(self):
        result = self.report["results"]
        for k in ("native", "wide_active"):
            stats = result[k]
            stats["lengths"]["4096"]["top"]["guarded"].update(hits=999, losses=1, changed=1)
            stats["consider_generation"] = False
        result["consider_generation"] = False
        self.assertEqual(r.verify(self.report), (True, False))

    def test_no_generation_when_either_neural_bound_exceeds_limit(self):
        result = self.report["results"]
        arm = result["native"]
        group = arm["lengths"]["4096"]["overall"]
        for key, scale in (("active", 8), ("all", 1)):
            group[key]["guarded_minus"]["neural"]["interval95"][1] = 0.00100001 * scale
        arm["consider_generation"] = False
        result["consider_generation"] = False
        self.assertEqual(r.verify(self.report), (True, False))

    def test_coordinated_mutations(self):
        for issue in ("restored", "percentile", "precision", "support"):
            with self.subTest(issue=issue):
                report = deepcopy(self.report)
                for precision in ("native", "wide_active"):
                    row = report["results"][precision]["lengths"]["4096"]
                    if issue == "restored":
                        row["reverts"]["guarded"] = 8192
                    elif issue == "support":
                        for key, scale in (("active", 8), ("all", 1)):
                            row["domains"]["qa"][key]["guarded_minus"]["neural"]["interval95"][
                                1
                            ] = (scale * 0.1)
                    elif precision == "wide_active" and issue == "percentile":
                        for key, scale in (("active", 8), ("all", 1)):
                            row["domains"]["math"][key]["guarded_minus"]["original"]["interval95"][
                                0
                            ] -= (scale * 0.01)
                    elif precision == "wide_active":
                        for group in (row["overall"], *row["domains"].values()):
                            for a in r.ARMS:
                                group["active"]["means"][a] += 0.0001
                                group["all"]["means"][a] += 0.0001 / 8
                                report["results"][precision]["short_minus_full"][a]["change"] = (
                                    0.5 + 0.0001 / 8
                                )
                with self.assertRaises(ValueError):
                    r.verify(report)

    def test_parent_anchor_and_receipt(self):
        self.parent["results"]["short_minus_full"]["cells"]["protected_copy"]["ci95"][0] -= 0.001
        self._pin()
        with self.assertRaises(ValueError):
            r.verify(self.report)

    def test_mutations(self):
        root = "results."
        short = root + "wide_active.lengths.4096."
        overall = short + "overall."
        first = root + "precision.4096.first_pair."
        total = root + "precision.4096.overall."
        for fields, value in [
            ("source.shared_receipt", "0" * 64),
            ("receipt", "c" * 64),
            (root + "intervals_verified", 64),
            (root + "original_comparison_passed", True),
            (root + "wide_active.draws", 9999),
            (root + "wide_active.primary_passed", 1),
            (root + "native.consider_generation", False),
            (short + "max_dense_error", 0.0),
            (short + "top.guarded.wins", True),
            (short + "top.shuffle.losses", 2),
            (short + "top.neural.changed", 8192),
            (short + "top.guarded.changed", 1),
            (short + "reverts.guarded", 5),
            (short + "reverts.shuffle", 8193),
            (overall + "tokens", 65535),
            (overall + "active_tokens", True),
            (overall + "inactive", 0.5),
            (overall + "active.means.neural", float("nan")),
            (overall + "all.means.original", 2.0),
            (overall + "all.guarded_minus.original.change", 1.0),
            (overall + "all.guarded_minus.shuffle.interval95", [0.1, 0.0]),
            (overall + "active.guarded_minus.original.interval95", [-0.01, 0.03]),
            (short + "domains.math.all.means.neural", 1.0),
            (root + "wide_active.short_minus_full.guarded.interval95", [0.1, 0.5]),
            (first + "failed_blocks", 14),
            (first + "failed_slots.guarded", 21),
            (first + "native_vs_dense.original", 0.00012),
            (first + "wide_vs_dense.shuffle", 5e-14),
            (total + "documents", 2),
            (total + "failed_blocks", 2048),
            (total + "failed_slots.original", 40),
            (total + "failed_slots.shuffle", 0),
            (total + "excess", 1e-9),
            (total + "wide_vs_dense.original", 1e-9),
            (total + "native_vs_dense.shuffle", 0.1),
            (root + "private_payload", ["redacted"]),
        ]:
            with self.subTest(field=fields):
                report = deepcopy(self.report)
                *prefix, key = fields.split(".")
                cell = report
                for field in prefix:
                    cell = cell[field]
                cell[key] = value
                with self.assertRaises(ValueError):
                    r.verify(report)


if __name__ == "__main__":
    unittest.main()
