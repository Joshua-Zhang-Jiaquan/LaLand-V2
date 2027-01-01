"""Generated predictions, gates, receipts and adversarial public summaries only."""

from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import short_reader_262 as recorder
from short_report_262 import GROUPS, verify_results, evidence as e
from short_report_262.__main__ import render


def pin(key):
    return sha256(key.encode()).hexdigest()


def raw(obj):
    return json.dumps(obj).encode()


def panel(mode="positive"):
    x = np.full((40, 2, 5, 256), 3.0)
    x[:, 1] += 0.125
    x[20:] += 0.25
    x[..., ::32] -= 0.125
    counts = [dict.fromkeys(recorder.COUNTS, 0) for _ in x]
    if mode == "positive":
        x[:, 0, 3] -= 0.375
        x[:, 0, 3, ::32] -= 0.25
    elif mode == "mixed":
        u = np.arange(-10, 10) / 64
        x[:, 0, 3] -= (0.25 + u.repeat(2))[:, None]
        x[:, 0, 2] -= 0.25
        x[:, 0, 4] -= 0.375
    elif mode == "tied":
        x[:, 1] = x[:, 0]
    if mode != "tied":
        for c in counts:
            c.update(
                changed_local=64,
                changed_buffer=40,
                changed_exchange=12,
                any_remote=4,
                true_remote=2,
            )
    anchors = x[:, :, 0].mean(axis=-1) - np.arange(40)[:, None] / 8192
    return recorder.report(x, counts, anchors)


def fake_gate(size):
    groups = {}
    for lang in (*GROUPS, "math", "qa"):
        g = dict(
            short=3.0,
            native16=3.125,
            reference=8834,
            reference_nll=3.0,
            limit=3 * 1.02,
            room=3 * 1.02 - 3,
        )
        if lang in GROUPS:
            g.update(
                candidate_hit=18,
                shortlist_hit=17,
                hit=16,
                region_hit=15,
                exact=15,
                removed=2,
                net=13,
                net_room=11,
                min_gap=300,
                region_room=1,
            )
        groups[lang] = g
    return dict(domains=groups, width=size, failed=[], passed=True)


def generated():
    # This is a wholly generated endpoint in the public receipt format.
    side = {k: pin(k) for k in ("previous", "current", "development", "extra", "profile", "replay")}
    prior = dict(
        arm="F2",
        step=11514,
        checkpoint=pin("old"),
        reported_gate=None,
        sidecars=dict(side, current=side["previous"]),
        cumulative_optimizer_gpu_hours=150.0,
        cumulative_trainer_gpu_hours=170.0,
    )
    interval = dict(
        updates=136,
        positions=570425344,
        seconds=9000,
        positions_per_second=570425344 / 9000,
        optimizer_gpu_hours=20,
        endpoint_busy=0.8,
        mean_board_fraction=0.4,
        peak_fraction=0.5,
        mean_max_rank_board_gib=32,
        peak_board_gib=40,
    )
    b = dict(
        version="cycle-four-checkpoint-v1",
        seed=42,
        arm="F2",
        previous=11514,
        step=11650,
        width=262144,
        positions=8926258176,
        checkpoint=pin("F2"),
        previous_checkpoint=pin("old"),
        reported_gate=True,
        development_nll=3.0,
        bytes=10,
        sidecars=side,
        updates_sha256=pin("updates"),
        sensor_windows=pin("windows"),
        sensor_intervals=135,
        periodic=dict(
            snapshots=100,
            mean_busy=0.7,
            mean_fraction=0.3,
            mean_used_gib=24,
            peak_used_gib=40,
            mean_watts=300,
        ),
        interval=interval,
        cumulative_optimizer_gpu_hours=170.0,
        cumulative_trainer_gpu_hours=191.0,
        protocol="9aa08e17f07081b04984dce374382b230d99a5adb48a90490a51144bd9cb1789",
        implementation="ed06dc2813a9d0a609d5b0c79c21c0db51adcbf2d67f7855f8c3713b11616071",
    )
    cards = {}
    reports = {"8834": pin("report")}
    for old, step, width in ((8834, 10882, 65536), (10882, 11394, 131072)):
        reports[str(step)] = pin("old" + str(step))
        cards["F2", step] = dict(
            previous=pin(str(old)),
            chain=pin(str(step)),
            passed=True,
            primary=fake_gate(width),
            reports=dict(reports),
        )
    g = dict(
        arm="F2",
        step=11650,
        seed=42,
        passed=True,
        registration=e.TICKET,
        split="development",
        previous=pin("11394"),
        chain=pin("11650"),
        primary=fake_gate(262144),
        extra=fake_gate(131072),
        reports={**reports, "11650": side["development"], "extra": side["extra"]},
    )
    m = dict(
        e.STUDY,
        reader=b["checkpoint"],
        boundary=sha256(raw(b)).hexdigest(),
        chain=g["chain"],
        primary=side["development"],
        extra=side["extra"],
        docs=pin("docs"),
        anchors=pin("anchors"),
        archive=pin("archive"),
        torch="2.8.0a0+5228986c39.nv25.06",
        numpy="1.26.4",
        code="3374ce521d80d9665aca58072d062ccce8f8aaa45b5c4f525d76d935de487562",
        results=panel(),
    )
    readers = {
        arm: dict(
            checkpoint=pin(arm),
            reported_gate=True,
            corpus=pin("corpus"),
            blocked=None,
            evidence=pin("e" + arm),
        )
        for arm in ("F1", "F2", "H1", "H2")
    }
    scores = {}
    for i, arm in enumerate(readers):
        a, b0 = (m["results"]["native"][k]["gpu"] + (i - 1) / 16 for k in ("short", "long"))
        for key, v in (("_4k", a), ("_full", b0), ("_gain", a - b0)):
            scores[arm + key] = dict(mean=v, ci95=[v, v], by_domain=dict.fromkeys(GROUPS, v))
    constructed = dict(
        documents=40,
        suffix=256,
        cap=262144,
        cases=pin("cases"),
        targets=pin("targets"),
        metrics=dict(nll=scores),
    )
    w = dict(
        version="cycle-four-window-gain-v1",
        ticket=e.TICKET,
        cap=262144,
        seed=42,
        step=11650,
        positions=b["positions"],
        split="development",
        readers=readers,
        results=dict(seed=42, draws=10000, constructed=constructed),
    )
    identity = dict(
        arm="F2",
        cycle=4,
        step=11650,
        seed=42,
        positions=b["positions"],
        source=e.SOURCE,
        release=e.RELEASE,
        checkpoint=b["checkpoint"],
    )
    m["inputs"] = e.digest(
        dict(
            version="short-reader-262-neural-v1",
            design=e.DESIGN,
            split="development",
            checkpoint=pin("F2"),
            identity=identity,
            boundary=m["boundary"],
            chain=g["chain"],
            decisions=[e.FIRST, *map(pin, ("8834", "10882", "11394", "11650"))],
            registration=e.TICKET,
            evidence=pin("eF2"),
            primary=side["development"],
            extra=side["extra"],
            release=pin("release"),
            coverage=e.COVERAGE,
            precision="cpu-bf16",
            reader="b2a49a3f4379b0de8bbeb648bf46676fbdc40f0447b13680b31cc8742ffd5218",
            code="d184dee646294490d5ac3c7687df6940c48e6c09f3fb6a01402159e7dae07587",
            constructed=pin("cases"),
            probe_constructed=pin("probe"),
        )
    )
    return m, b, g, w, (prior, cards)


class Public(TestCase):
    def setUp(self):
        self.m, self.b, self.g, self.w, self.past = generated()

    def audit(self, *, absent=False, publication=False, override=None, witness=None):
        window = Mock()
        window.exists.return_value = not absent
        window.is_symlink.return_value = False
        aggregate = raw(self.m) if override is None else override
        files = {
            Path("result"): aggregate,
            window: raw(self.w),
            e.ROOT / "boundary_snapshot/evidence/F2-11650.json": raw(self.b),
            e.ROOT / "gate_margins/evidence/F2-11650.json": raw(self.g),
        }
        old = e.read

        def synthetic(path, expected=None):
            if path == e.ROOT / "donor_65/coverage.json":
                return dict(
                    source=e.file_hash(e.ROOT / "donor_65/members.py"),
                    release=pin("release"),
                    domains={k: dict(rows=20, opportunities={"65536": 0}) for k in GROUPS},
                )
            if path == e.ROOT / "window_gain/evidence/windows-11394.json":
                return dict(
                    results=dict(constructed=dict(cases=pin("probe"), targets=pin("targets")))
                )
            return old(path, expected)

        with (
            patch.object(e, "payload", side_effect=files.__getitem__),
            patch.object(e, "read", side_effect=synthetic),
            patch.object(e, "past", return_value=self.past),
            patch.object(e, "WINDOW", window),
        ):
            return render(
                Path("result"), witness or sha256(aggregate).hexdigest(), publication=publication
            )

    def test_complete_and_interim(self):
        note = self.audit(publication=True)
        self.assertIn("Public cross-check complete", note)
        self.assertIn("both controls passed", note)
        self.assertIn("320 block starts", note)
        self.assertIn("Interim audit only", self.audit(absent=True))
        with self.assertRaises(ValueError):
            self.audit(absent=True, publication=True)
        self.m["results"] = panel("tied")
        self.assertIn("did not both pass", self.audit(absent=True))

    def test_witness_and_unexpected_fields(self):
        with self.assertRaises(ValueError):
            self.audit(witness=pin("incorrect"))
        with self.assertRaisesRegex(ValueError, "duplicate field"):
            self.audit(override=b'{"step":11650,' + raw(self.m)[1:])
        for k, bad in (
            ("seed", 42.0),
            ("step", 11649),
            ("positions", 1),
            ("arm", "F1"),
            ("pairs", 19),
            ("targets", 10239),
            ("mutations", 7),
            ("select", True),
            ("select", 0),
            ("label", 0),
            ("code", pin("other")),
            ("archive", self.m["docs"]),
            ("torch", "3.0"),
            ("population", "ordinary"),
            ("inputs", "?"),
        ):
            with self.subTest(key=k), patch.dict(self.m, {k: bad}), self.assertRaises(ValueError):
                self.audit(absent=True)

    def test_public_eligibility(self):
        for field, value in (
            ("reported_gate", False),
            ("width", 131072),
            ("checkpoint", pin("wrong")),
            ("sidecars", dict(self.b["sidecars"], extra=pin("wrong"))),
        ):
            with (
                self.subTest(key=field),
                patch.dict(self.b, {field: value}),
                patch.dict(self.m, boundary=sha256(raw(self.b)).hexdigest()),
                self.assertRaises(ValueError),
            ):
                self.audit(absent=True)
        for obj, key, bad in (
            (self.g, "chain", pin("other")),
            (self.g, "previous", pin("old")),
            (self.g["extra"], "passed", False),
            (self.g["primary"], "width", 65536),
            (self.g["reports"], "extra", pin("missed")),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                self.audit(absent=True)

    def test_gpu_means_require_window_when_present(self):
        a = self.m["results"]["native"]["short"]
        a.update(gpu=a["cpu"] - 0.25, mean_cpu_minus_gpu=0.25, mean_abs=0.25, max_abs=0.25)
        self.audit(absent=True)
        with self.assertRaisesRegex(ValueError, "GPU reference"):
            self.audit()

    def test_damaged_window_never_downgrades(self):
        panel = self.w["results"]["constructed"]
        for obj, key, bad in (
            (self.m, "inputs", pin("changed")),
            (self.w["readers"]["F2"], "evidence", pin("changed")),
            (self.w, "readers", {"F2": self.w["readers"]["F2"]}),
            (panel, "cases", pin("wrong")),
            (panel, "targets", pin("other")),
            (panel["metrics"]["nll"]["F2_4k"], "mean", 2.0),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                self.audit()


class Numbers(TestCase):
    def test_signs_and_clipping(self):
        for mode in ("tied", "mixed", "positive"):
            verify_results(panel(mode))
        r = panel("mixed")
        gain = r["outcomes"]["all"]["contrasts"]["distance"]
        for name, bad in (
            ("tied", True),
            ("removed", 2),
            ("median", -1.0),
            ("without_largest", 1.0),
            ("band95", [0.0, 1.0]),
            ("mean", -gain["mean"]),
            ("ci95", [1.0, -1.0]),
        ):
            with self.subTest(key=name), patch.dict(gain, {name: bad}), self.assertRaises(
                ValueError
            ):
                verify_results(r)

    def test_single_pair_with_improvement(self):
        x = np.full((40, 2, 5, 256), 3.0)
        x[0, 0, 3] -= 0.25
        counts = [dict.fromkeys(recorder.COUNTS, 0) for _ in x]
        counts[0].update(changed_local=80, changed_buffer=70, changed_exchange=70)
        r = recorder.report(x, counts, x[:, :, 0, 0])
        verify_results(r)
        comparison = r["outcomes"]["all"]["contrasts"]["distance"]
        self.assertEqual(comparison["removed"], 1)
        self.assertEqual(comparison["without_largest"], 0)
        self.assertGreater(comparison["mean"], 0)
        self.assertFalse(r["criteria"]["useful_beyond_131k"])
        with patch.dict(comparison, without_largest=1e-6), self.assertRaises(ValueError):
            verify_results(r)

    def test_causal_posterior(self):
        from suffix_cache.engine import score

        # A hit or miss at slot zero changes posterior odds before a later cue.
        rng = np.random.default_rng(19)
        x = np.empty((40, 2, 5, 256))
        x[:, :, 0] = rng.uniform(0.1, 12, (40, 2, 256)).astype(np.float32)
        counts = []
        y = np.zeros(256, dtype=np.uint32)
        for i in range(40):
            counts.append(
                dict(
                    changed_local=1,
                    changed_buffer=1,
                    changed_exchange=1,
                    any_remote=1,
                    true_remote=i % 2,
                )
            )
            for scope in range(1, 5):
                postings = [()] * 256
                if scope == 3:
                    postings[0] = ((90, 1 - i % 2, 16),)
                postings[45] = ((1000, 0, 6),)
                for base in range(2):
                    x[i, base, scope] = score(x[i, base, 0], y, postings)[0][2]
        r = recorder.report(x, counts, x[:, :, 0].mean(axis=2))
        verify_results(r)
        for key in ("first", "later"):
            self.assertNotEqual(r["outcomes"][key]["contrasts"]["distance"]["mean"], 0)

    def test_coverage_slot_and_decisions(self):
        r = panel()
        o = r["outcomes"]
        path = o["all"]["paths"]["short.local"]
        n = r["native"]["short"]
        for obj, key, bad in (
            (r["criteria"], "all_five", 1),
            (r["criteria"], "positive_lower_band", []),
            (r["criteria"], "useful_beyond_131k", False),
            (r["bootstrap"], "draws", 9999),
            (r["counts"]["all"], "any_remote", 0),
            (r["counts"]["english"], "true_remote", -1),
            (n, "mean_abs", 0.0),
            (n, "max_abs", 2.0),
            (n, "mean_cpu_minus_gpu", float("nan")),
            (o["later"], "radius", 1.0),
            (path, "ci95", [0.0, float("inf")]),
            (path["by_domain"], "english", 3.0),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                verify_results(r)
        for lang in ("all", *GROUPS):
            r["counts"][lang]["changed_exchange"] = 0
        with self.assertRaises(ValueError):
            verify_results(r)
        # Change both language means while preserving the pooled value.
        r = panel()
        for row in r["outcomes"]["first"]["paths"].values():
            row["by_domain"]["english"] += 0.125
            row["by_domain"]["chinese"] -= 0.125
        with self.assertRaisesRegex(ValueError, "first/later"):
            verify_results(r)
