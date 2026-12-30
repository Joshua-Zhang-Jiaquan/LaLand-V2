"""Independent checks with all 128 features and explicit page omissions."""

from decimal import Decimal as D, localcontext
import json
import math
import struct
import subprocess
import sys
import unittest

from wide_scan import scalar


def rounded(x):
    return D.from_float(struct.unpack("!f", struct.pack("!f", float(x)))[0])


def gate(floor, logit):
    a = D(floor)
    sig = rounded(1 / rounded(1 + rounded(D(-logit).exp())))
    return rounded(rounded(a) + rounded(rounded(1 - a) * sig))


def phi(x):
    """Uncompressed two-sided softmax with all dimensions present."""
    result = []
    for lead in (x, -x):
        exps = [D(v).exp() for v in [lead] + [0] * 63]
        denom = sum(exps)
        result.extend(rounded(D(32).sqrt() * z / denom) for z in exps)
    return result


def slow(p):
    """Decimal omission plus explicit binary64 scans of individual features."""
    f, low, high = gate("0.8", -10), gate("0.0001", -12), gate("0.0001", 8)
    q = phi(8)
    negative = [sum([x] * 16) for x in phi(-8)]
    positive = [sum([x] * 16) for x in q]
    selected = (p - 2, p - 3)
    logs = [0.0]
    rows = dict(native=[], reordered=[], powers=[], positive=[])
    exact = []
    for _ in range(p):
        logs.append(logs[-1] + math.log(float(f)))
    for a, b in zip(negative, positive, strict=True):
        z = D(0)
        full = keep = 0.0
        for i in range(p):
            z *= f
            full *= float(f)
            keep *= float(f)
            if i == p - 1:
                continue
            if i in selected:
                full += float(high) * float(b)
            else:
                z += low * a
                full += float(low) * float(a)
                keep += float(low) * float(a)
        exact.append(z)
        rows["positive"].append(keep)
        lw = math.log(float(high))
        for method in ("native", "reordered", "powers"):
            corrections = []
            for i in selected:
                if method == "native":
                    c = math.exp(lw - logs[i + 1] + logs[p])
                elif method == "reordered":
                    c = math.exp(lw + (logs[p] - logs[i + 1]))
                else:
                    c = float(high) * float(f) ** (p - 1 - i)
                corrections.append(c * float(b))
            rows[method].append(full - (corrections[0] + corrections[1]))
    exact_mass = sum(x * y for x, y in zip(q, exact, strict=True))
    return exact[0], exact_mass, {
        k: (v[0], math.fsum(float(x) * y for x, y in zip(q, v, strict=True)))
        for k, v in rows.items()
    }


class ScalarTests(unittest.TestCase):
    def test_four_page_reference(self):
        with localcontext() as ctx:
            ctx.prec = 96
            values = scalar.terms()
            self.assertEqual(values["forget"], gate("0.8", -10))
            self.assertEqual(values["low"], gate("0.0001", -12))
            self.assertEqual(values["high"], gate("0.0001", 8))
            weight = D(values["low"]) * D(values["forget"]) ** 3
            # Opposite softmax entries have product 1/(Z+ Z-) before scaling.
            denom = (D(8).exp() + 63) * (D(-8).exp() + 63)
            unrounded = weight * 16 * 64**2 / denom
            # numerics/exclusion-cpu.json, adversarial.fp64_reference
            self.assertTrue(math.isclose(float(unrounded), 1.857277406290587e-5, rel_tol=5e-15))
            coord, query = scalar.reference(4, values)
            self.assertLess(abs(coord / (weight * 16 * phi(-8)[0]) - 1), D("1e-75"))
            self.assertLess(abs(query / unrounded - 1), D("3e-8"))

    def test_sequential_oracle(self):
        with localcontext() as ctx:
            ctx.prec = 96
            for p in (4, 5, 11, 64):
                with self.subTest(p=p):
                    coord, mass, results = slow(p)
                    row = scalar.measure(p, scalar.terms())
                    ref = row["reference"]
                    self.assertLess(abs(D(ref["coordinate"]) / coord - 1), D("1e-75"))
                    self.assertLess(abs(D(ref["query"]) / mass - 1), D("1e-75"))
                    self.assertEqual(row["methods"].keys(), results.keys())
                    for key, (x, q) in results.items():
                        obs = row["methods"][key]
                        self.assertEqual((obs["coordinate"], obs["query"]), (x, q))
                        self.assertEqual(obs["coordinate_rel"], float(abs(D(x) / coord - 1)))
                        self.assertEqual(obs["query_rel"], float(abs(D(q) / mass - 1)))

    def test_page_bounds(self):
        for p in (3, 4.0, 32769, True):
            with self.subTest(p=p), self.assertRaises(ValueError):
                scalar.measure(p, scalar.terms())

    def test_cli(self):
        cmd = [sys.executable, "-S", scalar.__file__]
        report = subprocess.check_output(cmd)
        self.assertEqual(report, subprocess.check_output(cmd))
        data = json.loads(report)
        self.assertFalse(data["hardware_qualified"])
        self.assertEqual([r["pages"] for r in data["rows"]], [4, 64, 1024, 4096, 8192, 16384, 32768])
        for name, summary in data["summary"].items():
            rows = {r["pages"]: r["methods"][name] for r in data["rows"]}
            for key in ("query_rel", "coordinate_rel"):
                self.assertEqual(summary["max_" + key], max(r[key] for r in rows.values()))
            self.assertEqual(summary["query_limit_misses"],
                             [p for p, x in rows.items() if x["query_rel"] >= 5e-6])
            self.assertEqual(summary["nonpositive_feature_pages"],
                             [p for p, x in rows.items() if x["nonpositive_features"]])
            self.assertEqual(summary["nonpositive_query_pages"],
                             [p for p, x in rows.items() if x["query"] <= 0])


if __name__ == "__main__":
    unittest.main()
