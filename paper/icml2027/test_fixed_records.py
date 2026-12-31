"""Synthetic public packets only. No development rows or model files."""

from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

import fixed_records as f


def encode(x):
    return json.dumps(x, sort_keys=True).encode()


def h(x):
    return sha256(encode(x)).hexdigest()


def cell(x, domains=f.LANG):
    return dict(mean=x, ci95=[x - 0.001, x + 0.001], by_domain=dict.fromkeys(domains, x))


def split(x, y):
    return dict(all=cell(x), first=cell(y), later=cell((32 * x - y) / 31))


def family(values):
    contrasts = {}
    for k, x in zip(f.FAMILY, values, strict=True):
        contrasts[k] = dict(
            **cell(x),
            positive=40 if x > 0 else 0,
            negative=40 if x < 0 else 0,
            band95=[x - 0.0625, x + 0.0625],
        )
    flags = [r["band95"][0] > 0 for r in contrasts.values()]
    return dict(
        radius=0.0625,
        contrasts=contrasts,
        absolute_supported=flags[0],
        absolute_and_change=all(flags[:2]),
        two_read_advantage_and_change=all(flags[2:]),
    )


def outcomes(scale, late):
    return dict(
        exact=scale * 18,
        removed=scale,
        latest=scale * (13 if late else 11),
        stale=scale * (5 if late else 6),
        unrelated=scale * 16,
    )


def edits(scale):
    table = [[10, 1, 0], [2, 4, 0], [1, 0, 2]]
    return dict(
        start=outcomes(scale, False),
        end=outcomes(scale, True),
        learned=3 * scale,
        lost=scale,
        transitions=[[scale * v for v in row] for row in table],
    )


def gates(width, domains):
    d = {}
    for domain in domains:
        d[domain] = dict(short=4.0, native16=3.9)
        if domain in f.LANG:
            exact = 17 if width == 65536 else 18
            d[domain].update(
                candidate_hit=20,
                shortlist_hit=19,
                hit=18,
                region_hit=18,
                min_gap=width // 4,
                exact=exact,
                removed=1,
                net=exact - 1,
            )
    return dict(width=width, domains=d, passed=True, failed=[])


def counts(width, scale):
    d = outcomes(scale, True)
    if width == 65536:
        # Deliberately different primary trials. Never used in fixed transitions.
        d.update(exact=17 * scale, latest=5 * scale)
    return dict(
        **d,
        candidate_hit=20 * scale,
        shortlist_hit=19 * scale,
        hit=18 * scale,
        region_hit=18 * scale,
        min_gap=width // 4,
        net=d["exact"] - scale,
        n=scale * 20,
    )


def example():
    readers = {k: {} for k in f.STEPS}
    stages = {k: {} for k in f.STEPS}
    changes, groups, adj = {}, {}, {}
    z = dict(
        levels=stages,
        changes={f.CHANGE: changes},
        families={f.CHANGE: groups},
        adjacent={f.OLD: adj},
    )
    fixed = dict(
        version="fixed-131-v1",
        design=f.DESIGN,
        code=f.CODE,
        ticket=f.TICKET,
        seed=42,
        split="development",
        step=11394,
        width=131072,
        primary=False,
        exploratory=True,
        panels=dict(constructed=40, trials=40, targets=256, domains=list(f.LANG)),
        bootstrap=dict(seed=42, draws=10000, generator="PCG64", numpy="synthetic"),
        cases={key: h(key) for key in ("rows", "trials", "constructed")},
        transitions=list(f.STATES),
        readers=readers,
        results=z,
    )
    data = {f.FIXED: fixed}
    domains = (*f.LANG, "math", "qa")
    old = (-0.25, -0.125, 0.0625, 0.125)
    new = (-0.1875, 0.0625, 0.125, 0.375)
    for k, (width, positions) in f.STEPS.items():
        early = k == f.OLD
        metrics = dict(nll={}, first={})
        primary, arms, ordinary = {}, {}, {}
        z_w = dict(
            seed=42,
            draws=10000,
            ordinary=dict(
                cases=h("rows"),
                cap=16384,
                documents=256,
                suffix=256,
                targets=h("ordinary"),
                metrics=dict(nll=ordinary),
            ),
            constructed=dict(
                cases=h("text65" if early else "constructed"),
                cap=width,
                documents=40,
                suffix=256,
                targets=h("suffixes"),
                metrics=metrics,
            ),
            injected=dict(cases=h("trial65" if early else "trials"), cap=width, arms=arms),
        )
        data[f.WINDOW[k]] = dict(
            version="cycle-four-window-gain-v1",
            step=int(k),
            cap=width,
            seed=42,
            split="development",
            positions=positions,
            ticket=f.TICKET,
            readers=primary,
            results=z_w,
        )
        for i, a in enumerate(f.ARMS):
            chk = h([a, k, "ckpt"])
            main = h([a, k, "primary"])
            panel = h([a, k, "extra"]) if early else main
            side = dict(development=main)
            if early:
                side["extra"] = panel
            b = dict(
                version="cycle-four-checkpoint-v1",
                arm=a,
                width=width,
                step=int(k),
                positions=positions,
                seed=42,
                checkpoint=chk,
                reported_gate=True,
                sidecars=side,
                development_nll=3.9,
            )
            data[f.BOUNDARY[k, a]] = b
            reports = {"8834": h([a, 8834]), k: main}
            if early:
                reports["extra"] = panel
            else:
                reports[f.OLD] = readers[f.OLD][a]["primary"]
            chain = h([a, k, "chain"])
            data[f.GATE[k, a]] = dict(
                step=int(k),
                arm=a,
                passed=True,
                seed=42,
                split="development",
                registration=f.TICKET,
                reports=reports,
                chain=chain,
                previous=h([a, f.OLD, "chain"]) if not early else h(a),
                primary=gates(width, domains),
                extra=gates(131072, domains) if early else None,
            )
            readers[k][a] = dict(
                checkpoint=chk,
                positions=positions,
                primary=main,
                panel=panel,
                decision=chain,
                boundary=h(b),
            )
            primary[a] = dict(checkpoint=chk, reported_gate=True, blocked=None, corpus=h(k))
            ordinary[a + "_4k"] = cell(4.0, domains)
            ordinary[a + "_full"] = cell(3.9, domains)
            arms[a] = {d: counts(width, 2 if d == "all" else 1) for d in ("all", *f.LANG)}
            short = 4.0 if early else 3.75
            g = old[i] if early else new[i]
            stages[k][a] = dict(nll_4k=cell(short), nll_131k=cell(short - g), gain=split(g, 2 * g))
            for metric, loss, gain in (
                ("nll", short, g - 0.125 if early else g),
                ("first", short + 0.25, 2 * g - 0.03125 if early else 2 * g),
            ):
                m = metrics[metric]
                m[a + "_4k"], m[a + "_full"], m[a + "_gain"] = (
                    cell(loss),
                    cell(loss - gain),
                    cell(gain),
                )
                if i % 2:
                    m[a + "_vs_" + a[0] + "1_gain"] = cell(gain - m[a[0] + "1_gain"]["mean"])
            adj[a] = split(0.125, 0.03125)
            change = new[i] - old[i]
            changes[a] = dict(
                nll_4k=split(0.25, 0.25),
                nll_131k=split(0.25 + change, 0.25 + 2 * change),
                gain=cell(change),
                revision=dict(english=edits(1), chinese=edits(1), all=edits(2)),
            )
    for label, i in (("F", 1), ("H", 3)):
        advantage = new[i] - new[i - 1]
        groups[label] = family(
            (new[i], new[i] - old[i], advantage, advantage - old[i] + old[i - 1])
        )
    return data


class TestFixed(TestCase):
    def setUp(self):
        self.data = example()
        self.d = self.data[f.FIXED]
        self.z = self.d["results"]
        self.changes = self.z["changes"][f.CHANGE]
        self.family = self.z["families"][f.CHANGE]["F"]
        self.early = self.data[f.WINDOW[f.OLD]]["results"]
        self.late = self.data[f.WINDOW[f.NEW]]["results"]

    def reject(self, item, key, value):
        with patch.dict(item, {key: value}), self.assertRaises(ValueError):
            f.render(self.data)

    def test_synthetic_interim(self):
        text = f.render(self.data)
        self.assertIn("Matched 131K", text)
        self.assertNotIn(r"\begin{table}", text)
        self.assertIn("simultaneous", text)
        self.assertIn(f"{self.family['contrasts']['interaction']['mean']:+.5f}", text)
        self.assertIn(f"{self.z['adjacent'][f.OLD]['F2']['all']['mean']:+.5f}", text)
        self.assertFalse(self.family["absolute_supported"])  # Lower endpoint is exactly zero.
        self.reject(self.family, "absolute_supported", True)
        self.reject(self.family, "two_read_advantage_and_change", False)
        self.reject(self.d, "primary", True)
        self.reject(self.d["panels"], "constructed", 41)

    def test_public_chain(self):
        files = {name: encode(x) for name, x in self.data.items()}
        for name in (*f.CODE, "DESIGN.md"):
            file = "fixed_131/" + name
            files[file] = (f.INPUTS / file).read_bytes()
        pins = {name: h(self.data[name]) for name in f.SOURCES}
        self.assertEqual(len(pins), 11)
        self.assertEqual(len(f.BOUNDARIES), 8)
        with patch.dict(f.SOURCES, pins):
            self.assertEqual(f.load(files.__getitem__), self.data)
            for name in (*f.SOURCES, *f.BOUNDARIES):
                with (
                    self.subTest(name=name),
                    patch.dict(files, {name: files[name] + b" "}),
                    self.assertRaises(ValueError),
                ):
                    f.load(files.__getitem__)
        with patch.dict(f.SOURCES, {f.FIXED: None}), self.assertRaises(ValueError):
            f.load(files.__getitem__)

    def test_checkpoint_and_decision(self):
        reader = self.d["readers"][f.OLD]["F2"]
        self.reject(reader, "panel", reader["primary"])
        self.reject(reader, "decision", h("unknown"))
        self.reject(self.data[f.GATE[f.NEW, "F1"]], "previous", h("other"))
        self.reject(self.data[f.BOUNDARY[f.NEW, "H2"]], "reported_gate", False)
        self.reject(self.data[f.WINDOW[f.NEW]]["readers"]["F2"], "checkpoint", h("alien"))
        self.reject(self.d["readers"][f.NEW]["H1"], "positions", 1)

    def test_common_inputs_and_widths(self):
        wrong = self.early["injected"]["cases"]
        self.reject(self.d["cases"], "trials", wrong)
        self.reject(self.early["injected"], "cases", self.d["cases"]["trials"])
        self.reject(self.d["cases"], "constructed", self.early["constructed"]["cases"])
        self.reject(self.early["constructed"], "targets", h("other targets"))
        self.reject(self.late["ordinary"], "documents", 40)
        self.reject(self.late["injected"], "cap", 65536)
        self.reject(self.z["adjacent"], f.NEW, self.z["adjacent"][f.OLD])
        self.reject(self.z["changes"], "10882-10882", self.changes)
        self.reject(self.changes["F1"], "extra_65k_revision", self.changes["F1"]["revision"])

    def test_gains_and_matches(self):
        self.reject(self.z["levels"][f.NEW]["F2"], "nll_131k", cell(17.0))
        self.reject(self.z["levels"][f.OLD]["H2"]["gain"], "first", cell(0.0))
        self.reject(self.z["adjacent"][f.OLD]["H1"], "all", cell(-0.125))
        self.reject(self.z["adjacent"][f.OLD], "H1", split(0.125, 0.2))
        self.reject(self.changes["F1"]["nll_4k"], "later", cell(0.3))
        self.reject(self.changes["F2"], "nll_131k", split(0.25, 0.25))
        self.reject(self.changes["F2"]["gain"], "by_domain", {"english": 0.0, "chinese": 0.375})
        self.reject(self.late["constructed"]["metrics"]["nll"]["F2_gain"], "ci95", [0.01, 0.5])
        self.reject(self.late["constructed"]["metrics"]["first"], "H1_gain", cell(0.1))
        self.reject(self.late["constructed"]["metrics"]["nll"], "F2_vs_F1_gain", cell(0.0))

    def test_interaction_and_signs(self):
        r = self.family["contrasts"]
        self.reject(r["interaction"], "mean", -r["interaction"]["mean"])
        self.reject(r["change"], "band95", [-0.3, 0.3])
        self.reject(r["absolute"], "positive", True)
        self.reject(r["advantage"], "negative", 10)
        self.reject(r["change"], "positive", 0)
        self.reject(self.family, "radius", float("nan"))

    def test_transitions(self):
        r = self.changes["F2"]["revision"]
        self.reject(r["english"], "lost", 2)
        self.reject(r["chinese"]["start"], "stale", 3)
        self.reject(r["all"]["end"], "removed", 0)
        self.reject(r["all"], "transitions", [[20, 2, 0], [4, 7, 1], [2, 1, 3]])
        # Boolean entries are invalid counts.
        self.reject(r["all"], "transitions", [[20, 2, 0], [4, 8, 0], [2, 0, True]])
        self.reject(self.late["injected"]["arms"]["F2"]["english"], "latest", 7)
        early = self.data[f.GATE[f.OLD, "F2"]]
        self.reject(early["extra"]["domains"]["english"], "exact", 17)
        self.reject(early["extra"]["domains"]["english"], "min_gap", 16384)
        self.assertNotEqual(
            self.early["injected"]["arms"]["F2"]["all"]["latest"], r["all"]["start"]["latest"]
        )
        f.check(self.data)
