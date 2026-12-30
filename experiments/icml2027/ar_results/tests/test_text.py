"""Synthetic loss panels paired with the four registered software identities."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ar_results import text as t


def _sources():
    # Reconstruct the registered source records without importing a worker
    # or loading a checkpoint, packet, panel or evaluation report.
    root = Path(__file__).resolve().parents[2]
    package = root / "ar_effect"
    code = {p.name: sha256(p.read_bytes()).hexdigest() for p in package.glob("*.py")}
    external = {
        name: sha256((root / name).read_bytes()).hexdigest()
        for name in (
            "confirmation_training/binding.py",
            "loop_results/generation.py",
            "loop_effect/worker.py",
        )
    }
    common = dict(
        protocol="s21-fixed-state-development-v1",
        kind="text",
        split="development",
        device="cpu",
        precision="bf16",
        scheduled_training=False,
        eligible_for_nomination=False,
        exploratory=True,
        step=512,
        seed=42,
        parameters=200198305,
        arms=["bypass", "project", "one", "two"],
        checkpoint="41b6c70afca09808fa41629e0757094414f9860b2ddaff057bb9dc9f690cc486",
        sidecar="e5c0acf3a95b919bedaf7c66e75359f83c07da940142061a49b6a3cf89b84968",
        trainer="cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284",
        endpoint="fd66bcdabe340f12996b75b377bc8a81b109dd2b0b663c077e64c69a8fd1a31a",
        design="651a576b9bb54e62b81bd4d852fd382a63888938fee8869daec59607ffa9c536",
        implementation="9239b3521bc8f3e97bef7808b01fb53291ec08d4d3516f22622ec7fb7fba85c8",
        dependencies="3a19ec6a005593de861e75417eefcebe0e2228607cab70bd94914f84382c154d",
        evaluator="72c1e50d31563ba765cad9c3c9259cd74110eef5908de6c918de10c3fb63e96c",
        panel="214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2",
        tokenizer="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        bootstrap_seed=20261230,
        draws=10000,
        torch="2.8.0a0+5228986c39.nv25.06",
        numpy="1.26.4",
    )
    recurrent = dict(
        arm="s30-flat-ar-loop-s42",
        endpoint="d7b6b3a6b476cf4bc8a70cb19f5a27cf2fd93028bc1ce72afae9abcf7e419236",
        checkpoint="8f069328a0853a093d5a13997ab2c8e38029059b8a60909d9658c35f3b5cf815",
        sidecar="8153adfbedf37c51e0fbc6cab0447e302f29839c007823b88d847bc7de2a6d78",
    )
    reference = dict(
        arm="s29-flat-ar-s42",
        parameters=199690785,
        arms=["s29"],
        endpoint="bfb9e89840bf59b53287ab25b50f0920b3e02ff6ef8ae90e6496878ccbea4ced",
        checkpoint="f35cde8b735cdb4f5ef6f4c569ad16198ff8d8a2ca7e3a20aed1efb613db51cd",
        sidecar="caa75adb90066830f53c358fd74af6e4e0fc53fec8b073877ce62dcd6654850a",
    )
    sources = {}
    for part in ("4096", "16384", "base4096", "base16384"):
        parent = dict(common, part=part.removeprefix("base"))
        model = reference if part.startswith("base") else recurrent
        sources[part] = dict(
            parent,
            **model,
            part=part,
            protocol="flat-ar-depth-development-v1",
            dependencies=t.digest(dict(external, common=parent)),
            implementation=t.digest(code),
            design=sha256((package / "DESIGN.md").read_bytes()).hexdigest(),
        )
    return sources


def _point(x):
    return dict(estimate=float(x), ci95=[x - 1 / 128, x + 1 / 128])


def _group(scale, domain, n, effect):
    view = dict(documents=n, tokens=n * 256)
    ref = dict(view)
    if scale > 0:
        view["rms"] = {name: _point((1 + domain + i / 4) * scale) for i, name in enumerate(t.RMS)}
    for key in ("loss", "first"):
        x = 5.0 + domain / 4 if key == "loss" else 2.0 + domain / 2
        step = effect if key == "loss" else 1 / 4
        scores = dict(
            bypass=x, project=x - 1 / 4, one=x - 1 / 8, two=x - 1 / 8 + step, s29=x + 1 / 8
        )

        def contrast(name):
            a, b = name.split("_minus_")
            return _point((scores[a] - scores[b]) * scale)

        view[key] = dict(
            arms={name: _point(scores[name] * scale) for name in t.ARMS},
            contrasts={name: contrast(name) for name in t.CONTRASTS},
        )
        ref[key] = dict(
            s29=_point(scores["s29"] * scale),
            **{name: contrast(name) for name in ("two_minus_s29", *t.TERMS)},
        )
    return view, ref


def _report(effect=-0.125):
    def panel(scale, index):
        return dict(
            overall=_group(scale, 1.5, 256, effect)[index],
            domains={d: _group(scale, i, 64, effect)[index] for i, d in enumerate(t.DOMAINS)},
        )

    def summary(index):
        return dict(
            seed=20261230,
            draws=10000,
            lengths={"4096": panel(0.5, index), "16384": panel(1.0, index)},
            short_minus_full=panel(-0.5, index),
        )

    sources = _sources()
    return dict(
        sources=sources,
        seals={k: s * 64 for k, s in zip(sources, "abcd", strict=True)},
        results=dict(summary(0), decomposition=summary(1)),
    )


class Text(unittest.TestCase):
    def setUp(self):
        self.report = _report()

    def test_registered_sources_and_conditional_primary(self):
        self.assertEqual({k: t.digest(v) for k, v in self.report["sources"].items()}, t.SOURCES)
        self.assertEqual(t.verify(self.report), "benefit")
        self.assertEqual(t.verify(_report(0.125)), "harm")
        for effect in (-1 / 128, 0.0, 1 / 128):
            self.assertEqual(t.verify(_report(effect)), "unresolved")

    def test_reject_identity_and_coverage_changes(self):
        for k in t.SOURCES:
            row = deepcopy(self.report)
            row["sources"][k].update(checkpoint="0" * 64)
            with self.assertRaises(ValueError):
                t.verify(row)
        for change in (
            lambda r: r["sources"].pop("base4096"),
            lambda r: r["seals"].update(base4096="b" * 64),
            lambda r: r["seals"].update(base16384="c" * 63),
            lambda r: r.update(rows=[]),
            lambda r: r["results"].update(draws=10000.0),
            lambda r: r["results"]["decomposition"].update(seed=20261229),
            lambda r: r["results"]["decomposition"]["lengths"].pop("4096"),
            lambda r: r["results"]["lengths"]["16384"]["domains"].pop("chinese"),
            lambda r: r["results"]["short_minus_full"]["overall"].update(rms={}),
            lambda r: r["results"]["decomposition"]["short_minus_full"]["overall"].update(
                tokens=65536.0
            ),
        ):
            row = deepcopy(self.report)
            change(row)
            with self.assertRaises(ValueError):
                t.verify(row)

    def test_reject_means_bounds_and_decomposition_changes(self):
        for change in (
            lambda v, r: v["rms"].pop("first_rms"),
            lambda v, r: v["rms"]["second_rms"].update(estimate=1.25),
            lambda v, r: v["rms"]["plan_rms"].update(ci95=[-1.0, 3.0]),
            lambda v, r: v["first"]["arms"]["project"].update(ci95=[2.0, 200.0]),
            lambda v, r: v["loss"]["arms"]["two"].update(estimate=float("inf")),
            lambda v, r: v["loss"]["contrasts"]["two_minus_bypass"].update(estimate=0.5),
            lambda v, r: v["loss"]["contrasts"]["two_minus_project"].update(ci95=[-20.0, 0.0]),
            lambda v, r: r.update(documents=63),
            lambda v, r: r["loss"].pop("one_minus_project"),
            lambda v, r: r["first"]["s29"].update(ci95=[0.0, 300.0]),
            lambda v, r: r["first"]["two_minus_one"].update(estimate=0.5),
            lambda v, r: r["loss"]["bypass_minus_s29"].update(estimate=-1.0),
            lambda v, r: r["first"]["two_minus_s29"].update(estimate=1.25),
            lambda v, r: r["loss"]["two_minus_s29"].update(ci95=[0.0, -1.0]),
            lambda v, r: r["loss"]["s29"].update(estimate=True),
            lambda v, r: r["loss"]["s29"].update(cases=[]),
            lambda v, r: r["loss"]["one_minus_project"].update(ci95=[0.0, 1.0]),
            lambda v, r: v["first"]["contrasts"]["project_minus_bypass"].update(ci95=[-0.4, 0.0]),
        ):
            row = deepcopy(self.report)
            data = row["results"]
            change(
                data["lengths"]["16384"]["domains"]["math"],
                data["decomposition"]["lengths"]["16384"]["domains"]["math"],
            )
            with self.assertRaises(ValueError):
                t.verify(row)

    def test_reject_internally_consistent_but_unmatched_length_delta(self):
        bad = _report(0.125)["results"]
        data = self.report["results"]
        data["short_minus_full"] = bad["short_minus_full"]
        data["decomposition"]["short_minus_full"] = bad["decomposition"]["short_minus_full"]
        with self.assertRaises(ValueError):
            t.verify(self.report)

    def test_refuse_an_unmatched_s29_length_even_with_consistent_decomposition(self):
        delta = self.report["results"]["decomposition"]["short_minus_full"]
        for group in (delta["overall"], *delta["domains"].values()):
            for key, shift in (("s29", 1), ("two_minus_s29", -1), ("bypass_minus_s29", -1)):
                point = group["first"][key]
                point["estimate"] += shift / 16
                point["ci95"] = [x + shift / 16 for x in point["ci95"]]
        with self.assertRaises(ValueError):
            t.verify(self.report)

    def test_independently_ordered_sums_can_differ_by_roundoff(self):
        ref = self.report["results"]["decomposition"]["lengths"]["16384"]
        ref["overall"]["loss"]["two_minus_one"]["ci95"][1] += 1e-13
        self.assertEqual(t.verify(self.report), "benefit")

    def test_pair_and_public_cli(self):
        raw = t.encode(self.report)
        pin = sha256(raw).hexdigest()
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            a, b = root / "a", root / "b"
            a.write_bytes(raw)
            b.hardlink_to(a)
            with self.assertRaises(ValueError):
                t.export(a, b, pin)
            b.unlink()
            b.symlink_to(a)
            with self.assertRaises(ValueError):
                t.export(a, b, pin)
            b.unlink()
            b.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                t.export(a, b, pin)
            a.write_bytes(b.read_bytes())
            with self.assertRaises(ValueError):
                t.export(a, b, sha256(a.read_bytes()).hexdigest())
            a.write_bytes(raw)
            b.write_bytes(raw)
            with self.assertRaises(ValueError):
                t.export(a, b, "9" * 64)
            with (
                patch.object(sys, "argv", ["review", "--pair", str(a), str(b), "--sha256", pin]),
                io.TextIOWrapper(io.BytesIO()) as out,
                redirect_stdout(out),
            ):
                t.main()
                self.assertEqual(out.buffer.getvalue(), raw)
            with (
                patch.object(sys, "argv", ["review", "--pair", str(a), str(b)]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                t.main()
            path = root / "s30-ar-text.json"
            path.write_bytes(raw)
            with patch.object(t, "SCREENS", root):
                with (
                    patch.object(sys, "argv", ["review", "--sha256", pin]),
                    redirect_stdout(io.StringIO()) as status,
                ):
                    t.main()
                    self.assertEqual(
                        status.getvalue().splitlines(),
                        ["Verified S30 text aggregates with primary outcome benefit"],
                    )
                self.assertEqual(t.published(pin), self.report)
                path.write_bytes(raw + b" ")
                with self.assertRaises(ValueError):
                    t.published(pin)
