"""Generated evidence only. Exercise the exact stdlib entry point without loading a model."""

from copy import deepcopy
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

spec = spec_from_file_location(
    "short_endpoint_table", Path(__file__).parents[1] / "table.py"
)
t = module_from_spec(spec)
spec.loader.exec_module(t)

from gate_margins.tests.test_table import dummy
from short_report_262 import BOOTSTRAP, evidence


def pin(value):
    return sha256(str(value).encode()).hexdigest()


def raw(x):
    return json.dumps(x, sort_keys=True).encode()


def witness(x):
    return sha256(raw(x)).hexdigest()


def level(x):
    return dict(mean=x, ci95=[x, x], by_domain=dict(english=x, chinese=x))


def scores(win=False):
    gain = 0.125 if win else 0.0
    v = dict(
        **level(gain),
        band95=[gain, gain],
        positive=20 * win,
        negative=0,
        tied=20 * (not win),
        median=gain,
        removed=3 * win,
        without_largest=gain,
    )
    result = dict(
        paths={
            name: level(3.0 - gain if name == "short.full" else 3.0) for name in t.PATHS
        },
        contrasts={k: deepcopy(v) for k in t.CONTROLS},
        radius=0.0,
    )
    counts = (
        "changed_buffer",
        "changed_exchange",
        "changed_local",
        "any_remote",
        "true_remote",
    )
    return dict(
        bootstrap=BOOTSTRAP.copy(),
        outcomes={s: deepcopy(result) for s in t.SLOTS},
        native={
            n: dict(cpu=3.0, gpu=3.0, mean_cpu_minus_gpu=0.0, mean_abs=0.0, max_abs=0.0)
            for n in t.BASES
        },
        counts={
            k: dict.fromkeys(counts, win * n)
            for k, n in (("english", 20), ("chinese", 20), ("all", 40))
        },
        criteria=dict(
            positive_lower_band=list(t.CONTROLS) if win else [],
            all_five=win,
            useful_beyond_262k=win,
        ),
    )


def fixtures():
    records, files, stages, pins = {}, {}, {}, {}
    chains = [t.FIRST, t.BASE["F2"]]
    hashes = {"8834": pin("start")}
    for n, width in ((10882, 65536), (11394, 131072), *t.STAGES.items()):
        side = dict(development=pin(-n))
        hashes[str(n)] = side["development"]
        reports = hashes.copy()
        probe = n in (10882, 11650)
        if probe:
            reports["extra"] = side["extra"] = pin("extra" + str(n))
        card = dict(
            step=n,
            seed=42,
            registration=t.TICKET,
            arm="F2",
            passed=True,
            split="development",
            chain=pin(n),
            previous=chains[-1],
            reports=reports,
            primary=dummy(width),
            extra=dummy(131072) if probe else None,
        )
        files[f"gate_margins/evidence/F2-{n}.json"] = card
        chains.append(card["chain"])
        record = records["F2", n] = dict(
            checkpoint=pin("reader" + str(n)),
            reported_gate=True,
            sidecars=side,
            positions=10**10 if n == 11778 else 8926258176,
        )
        if n not in t.STAGES:
            continue
        files[f"boundary_snapshot/evidence/F2-{n}.json"] = record
        f2 = dict(
            checkpoint=record["checkpoint"],
            reported_gate=True,
            blocked=None,
            evidence=pin("evidence" + str(n)),
        )
        panel = dict(
            cap=width,
            targets=pin("suffix"),
            cases=pin("cases" + str(n)),
            documents=40,
            suffix=256,
            metrics=dict(nll=dict(F2_4k=level(3.0), F2_full=level(3.0))),
        )
        window = dict(
            version="cycle-four-window-gain-v1",
            step=n,
            cap=width,
            ticket=t.TICKET,
            positions=record["positions"],
            split="development",
            seed=42,
            readers=dict(F1={}, H1={}, H2={}, F2=f2),
            results=dict(constructed=panel),
        )
        files[f"window_gain/evidence/windows-{n}.json"] = window
        pins[n] = witness(window)
        stages[str(n)] = dict(
            boundary=witness(record), evidence=f2["evidence"], cases=panel["cases"]
        )
    approval = dict(profile=t.TICKET, chains=chains, stages=stages)
    code, impl, reader = t.implementations("2.9.0")
    common = dict(
        t.IDENTITY,
        reader=reader,
        torch="2.9.0",
        numpy="1.26.4",
        checkpoint=record["checkpoint"],
    )
    binding = dict(
        common,
        version="paired-final-development-v1",
        design=t.PARENT,
        implementation=impl,
        schedule=t.SCHEDULE.copy(),
        approval=approval,
    )
    effects = {
        s: dict(
            live_full=dict(mean=3.0, ci95=[3.0, 3.0], by_domain=dict(en=3.0, zh=3.0))
        )
        for s in t.SLOTS
    }
    prior = dict(
        binding=binding,
        ordered=pin("order"),
        receipt=pin("prior"),
        results=dict(
            effects=effects,
            parents=40,
            pairs=20,
            targets=10240,
            draws=10000,
            seed=42,
            cluster_counts=dict(en=10, zh=10),
        ),
        anchor_comparison=dict(
            reported_gpu_nll=3.0, cpu_minus_gpu=0.0, max_abs_per_history=0.0
        ),
    )
    files["remote_endpoint/evidence/step-11778.json"] = prior
    data = dict(
        common,
        version="short-endpoint-v1",
        code=code,
        design=t.DESIGN,
        select=False,
        boundaries=[s["boundary"] for s in stages.values()],
        chain=chains[-1],
        source=t.digest(binding),
        evidence=witness(prior),
        receipt=prior["receipt"],
        geometry=t.GEOMETRY.copy(),
        docs=pin("docs"),
        anchors=pin("anchors"),
        archive=pin("new"),
        pairs=20,
        local_mutations=4,
        targets=10240,
        results=scores(),
    )
    files["report.json"] = data
    return records, pins, files


class Table(TestCase):
    def setUp(self):
        records, self.pins, self.files = fixtures()
        self.result = self.files["report.json"]
        self.previous = self.files["remote_endpoint/evidence/step-11778.json"]
        self.window = self.files["window_gain/evidence/windows-11778.json"]

        def payload(path):
            return raw(self.files[str(path.relative_to(t.ROOT))])

        self.enterContext(
            patch.object(
                t, "run_path", return_value=dict(PINS=self.pins, report=lambda: None)
            )
        )
        self.enterContext(patch.object(t, "boundaries", return_value=records))
        self.enterContext(patch.object(evidence, "payload", side_effect=payload))

        def file_hash(path):
            if path.parent == t.ROOT / "boundary_snapshot/evidence":
                return sha256(payload(path)).hexdigest()
            return evidence.file_hash(path)

        self.enterContext(patch.object(t, "file_hash", side_effect=file_hash))

    def audit(self, expected=None, previous=None):
        # Re-pin the supplied documents to test more than simple byte-level identity.
        self.result["evidence"] = witness(self.previous)
        return t.render(
            t.ROOT / "report.json",
            expected or witness(self.result),
            previous or witness(self.previous),
        )

    def test_published_report_and_nonmutation(self):
        for win in (True, False):
            data = self.result["results"] = scores(win)
            saved = deepcopy(data)
            t.check_scores(
                data,
                self.previous,
                self.window["results"]["constructed"]["metrics"]["nll"],
            )
            self.assertEqual(data, saved)
            text = self.audit()
            self.assertIn(
                "cleared the joint test" if win else "did not clear the joint test",
                text,
            )
            self.assertIn("265,985", text)
            self.assertIn("9,920 later positions", text)
            self.assertNotIn("131,073", text)
            self.assertNotIn(str(t.ROOT), text)

    def test_wrong_witness(self):
        for args in (
            dict(expected=pin("x")),
            dict(previous=pin("x")),
            dict(previous="invalid"),
        ):
            with self.assertRaises(ValueError):
                self.audit(**args)

    def test_reject_changed_source_or_result(self):
        r, p = self.result, self.previous
        gate = self.files["gate_margins/evidence/F2-11650.json"]
        for where, key, bad in (
            (r, "positions", 9999999999),
            (r, "select", 0),
            (r, "archive", p["receipt"]),
            (r, "chain", pin("older")),
            (r, "source", pin("wrong")),
            (r, "reader", pin(8)),
            (r, "boundaries", r["boundaries"][::-1]),
            (r["geometry"], "exchange", 262144),
            (r["results"]["criteria"], "useful_beyond_262k", True),
            (r["results"]["criteria"], "useful_beyond_131k", False),
            (
                r["results"]["outcomes"]["later"]["contrasts"]["distance"],
                "band95",
                [1.0, 2.0],
            ),
            (r["results"]["counts"]["all"], "true_remote", 1),
            (p["binding"], "implementation", pin("other")),
            (p["results"]["effects"]["first"]["live_full"], "ci95", [2.75, 3.0]),
            (p["results"]["effects"]["later"]["live_full"]["by_domain"], "en", 2.0),
            (p["anchor_comparison"], "max_abs_per_history", 0.2),
            (gate, "extra", None),
            (gate, "passed", False),
        ):
            with (
                self.subTest(key=key),
                patch.dict(where, {key: bad}),
                self.assertRaises(ValueError),
            ):
                self.audit()

    def test_require_window_bindings_and_gpu_anchors(self):
        panel = self.window["results"]["constructed"]
        for where, key, bad in (
            (self.window, "readers", {"F2": self.window["readers"]["F2"]}),
            (panel, "cases", pin("mismatch")),
            (panel, "targets", pin("wrong targets")),
            (panel["metrics"]["nll"]["F2_4k"], "mean", 4.0),
            (panel["metrics"]["nll"]["F2_full"], "mean", 4.0),
        ):
            with (
                self.subTest(key=key),
                patch.dict(where, {key: bad}),
                self.assertRaises(ValueError),
            ):
                self.pins[11778] = witness(self.window)
                self.audit()
        del self.pins[11778]
        with self.assertRaisesRegex(ValueError, "pending"):
            self.audit()
