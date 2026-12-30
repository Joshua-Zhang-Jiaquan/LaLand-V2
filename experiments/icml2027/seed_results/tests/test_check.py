"""Synthetic treatment summaries anchored to the published aggregate report."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from seed_results.check import check


PATH = (
    Path(__file__).resolve().parents[4] / "results/icml2027/screens/s24-latent-persistent-s42.json"
)


def _delta(unit, value=0.0):
    return dict(estimate=value, ci95=[value, value], unit=unit)


def _fixture(report):
    endpoint = report["intervals"][-1]["development"]
    ref = endpoint["linked"]
    legacy = dict(
        overall=deepcopy(ref["overall"]),
        tasks={k: deepcopy(x["learned"]) for k, x in ref["tasks"].items()},
        languages={k: deepcopy(x["learned"]) for k, x in ref["languages"].items()},
    )
    effects = {"page_recall": _delta("pages")}
    for name in legacy["overall"]["learned"]:
        token = name in ("masked_nll", "causal_nll")
        effects["learned_" + name] = _delta("tokens" if token else "answers")
    linked = dict(legacy=legacy, aligned=deepcopy(legacy), aligned_minus_legacy=effects)
    baseline = {}
    for key in (
        "exact",
        "removed",
        "latest",
        "stale",
        "unrelated",
        "net",
        "first",
        "nll",
        "shortlist_hit",
        "region_hit",
        "candidate_hit",
        "hit",
    ):
        languages = {}
        for lang in ("english", "chinese"):
            scores = endpoint["domains"][lang]
            languages[lang] = scores["mean_nll"] if key == "nll" else scores[key] / 20
        baseline[key] = dict(languages=languages, overall=sum(languages.values()) / 2)
    single = dict(
        legacy=baseline,
        aligned=deepcopy(baseline),
        aligned_minus_legacy={k: _delta("documents") for k in baseline},
    )
    work = dict(
        queries=512,
        legacy_positions=523264,
        aligned_positions=7880704,
        single_key_positions_per_condition=2616320,
        paired_routes=672,
        latent_changed=512,
        latent_max_abs=0.25,
    )
    return dict(
        protocol="s24-development-seed-replay-v1",
        scope="development_diagnostic",
        span=16384,
        step=512,
        elapsed_seconds=31.0,
        hardware=dict(device="NVIDIA H100", precision="bf16", world=8, cuda="12.8", torch="2.8"),
        results=dict(
            legacy_exact_replay=True,
            bootstrap_draws=10000,
            bootstrap_seed=42,
            prefill=work,
            linked=linked,
            single_key=single,
        ),
    )


class AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = json.loads(PATH.read_text())

    def setUp(self):
        self.summary = _fixture(self.reference)
        self.link = self.summary["results"]["linked"]
        self.probe = self.summary["results"]["single_key"]

    def test_unchanged(self):
        checked = check(self.summary, self.reference)
        self.assertEqual(checked["committed_positions"], 13636608)
        self.assertEqual(checked["linked"]["legacy_exact"], 229)
        self.assertEqual(checked["single_key"]["legacy_exact"], 6)
        self.assertEqual(json.loads(json.dumps(checked, allow_nan=False)), checked)

    def test_weighted_effects_and_signed_net(self):
        # Add one unit of NLL on all English math answers only.
        linked = self.link["aligned"]
        linked["languages"]["english"]["causal_nll"] += 226 / 994
        linked["tasks"]["math"]["causal_nll"] += 226 / 463
        linked["overall"]["learned"]["causal_nll"] += 226 / 1999
        self.link["aligned_minus_legacy"]["learned_causal_nll"] = dict(
            estimate=226 / 1999, ci95=[0.10, 0.13], unit="tokens"
        )
        # Three removed successes exceed the single English intact success.
        aligned = self.probe["aligned"]
        aligned["removed"] = dict(overall=3 / 40, languages=dict(english=3 / 20, chinese=0.0))
        aligned["net"] = dict(overall=3 / 40, languages=dict(english=-2 / 20, chinese=5 / 20))
        changes = self.probe["aligned_minus_legacy"]
        changes["removed"] = dict(estimate=3 / 40, ci95=[0, 6 / 40], unit="documents")
        changes["net"] = dict(estimate=-3 / 40, ci95=[-6 / 40, 0], unit="documents")
        self.assertEqual(check(self.summary, self.reference)["single_key"]["net_delta"], -3 / 40)
        linked["overall"]["learned"]["causal_nll"] += 226 / 2048 - 226 / 1999
        with self.assertRaises(ValueError):
            check(self.summary, self.reference)

    def test_reject_malformed_and_infeasible(self):
        mutations = [
            ("scope", "confirmation"),
            ("elapsed_seconds", float("inf")),
            ("hardware.world", 1),
            ("results.legacy_exact_replay", 1),
            ("results.bootstrap_draws", 9999),
            ("results.prefill.latent_changed", False),
            ("results.prefill.latent_max_abs", 0),
            ("results.prefill.aligned_positions", 7880704 - 32),
            ("results.prefill.paired_routes", 671),
            ("results.linked.legacy.languages.english.exact", 0.0),
            ("results.linked.aligned.overall.tokens", 2048),
            ("results.linked.aligned.overall.exact_given_all", 0.0),
            ("results.linked.aligned.overall.stale_page_rate", 1.0),
            ("results.linked.aligned.tasks.math.stale_rate", 0.0),
            ("results.linked.aligned.tasks.update.stale_rate", 1.0),
            ("results.linked.aligned.languages.chinese.stale_rate", 1 / 128),
            ("results.linked.aligned_minus_legacy.learned_exact.estimate", -0.25),
            ("results.linked.aligned_minus_legacy.learned_exact.ci95", [-0.9, 0.8]),
            ("results.linked.aligned_minus_legacy.learned_masked_nll.unit", "answers"),
            ("results.linked.aligned_minus_legacy.learned_stale_rate.ci95", [-0.5, 0.5]),
            ("results.linked.aligned_minus_legacy.page_recall.ci95", [0, 0.0001]),
            ("results.single_key.aligned.hit.languages.english", 0.95),
            ("results.single_key.aligned.exact.languages.chinese", 0.225),
            ("results.single_key.aligned.stale.languages.english", 1.0),
            ("results.single_key.aligned_minus_legacy.net.ci95", [-0.05, 0.05]),
            ("results.single_key.aligned_minus_legacy.exact.ci95", [0.01, -0.01]),
            ("results.single_key.aligned_minus_legacy.nll.ci95", [0.0, float("nan")]),
            ("results.single_key.aligned_minus_legacy.nll.unit", "tokens"),
        ]
        for path, value in mutations:
            with self.subTest(path=path):
                packet = deepcopy(self.summary)
                obj = packet
                *parents, key = path.split(".")
                for k in parents:
                    obj = obj[k]
                obj[key] = value
                with self.assertRaises(ValueError):
                    check(packet, self.reference)

    def test_rate_change_keeps_task_and_language_denominators(self):
        aligned = self.link["aligned"]
        # One additional English success on a complete update read.
        aligned["overall"]["learned"]["exact"] += 1 / 512
        aligned["overall"]["exact_given_all"] = 230 / 359
        aligned["tasks"]["update"]["exact"] += 1 / 128
        aligned["languages"]["english"]["exact"] += 1 / 256
        self.link["aligned_minus_legacy"]["learned_exact"] = dict(
            estimate=1 / 512, ci95=[0, 3 / 512], unit="answers"
        )
        self.assertEqual(check(self.summary, self.reference)["linked"]["aligned_exact"], 230)
        aligned["overall"]["exact_given_all"] = 231 / 359
        with self.assertRaises(ValueError):
            check(self.summary, self.reference)

    def test_wrong_anchor_and_missing_stale(self):
        report = deepcopy(self.reference)
        report["seed"] = 43
        with self.assertRaises(ValueError):
            check(self.summary, report)
        del self.link["aligned"]["tasks"]["update"]["stale_rate"]
        with self.assertRaises(ValueError):
            check(self.summary, self.reference)
