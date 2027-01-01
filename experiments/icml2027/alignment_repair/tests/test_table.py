"""Anonymous fabricated summaries exercise publication checks without any real observations."""

from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from alignment_repair import table as t


def level(value):
    return dict(mean=value, ci95=[value, value], by_domain=dict.fromkeys(t.GROUPS, value))


def view(n):
    counts = dict(armed=n, windows=n, active=2*n, post_update=n, hypotheses=6*n,
                  covered=2*n, distribution_changed=n, wins_base=2*n, losses_base=0,
                  wins_uniform=n, losses_uniform=0)
    for k in t.METRICS:
        counts[k+"_histories"] = n
        counts[k+"_pairs"] = n//2
    return counts


def example(active):
    parent = dict(numpy="1.test", bootstrap=dict(seed=42, draws=10000, clusters=20, per_language=10),
                  results={}, activity={})
    d = dict(version="alignment-repair-v1", design=t.DESIGN, implementation=t.IMPLEMENTATION,
             parent=t.PARENT, step=11778, arm="F2", positions=10**10, seed=42, split="development",
             population="constructed", select=False, width=524288, opening=258048,
             pairs=20, targets=10240, numpy="1.test", bootstrap=parent["bootstrap"].copy(),
             criteria=dict(positive_lower=list(t.CONTROL) if active else [], all_three=active),
             max_error=1e-15, max_excess=dict(repair=0., uniform=0., exchange=0.),
             results={}, activity={})
    counts = {}
    for g, n in (("all", 40), ("english", 20), ("chinese", 20)):
        parent["activity"][g] = dict(match=n)
        counts[g] = dict(any_remote=n, true_remote=0)
        d["activity"][g] = dict(intact=view(n if active else 0), exchanged=view(0), joint_active=0)
    for slot, size in (("all", 256), ("first", 8), ("later", 248)):
        parent["results"][slot] = dict(levels=dict(keyed=level(4.)))
        z = 1/size if active and slot != "first" else 0.
        levels = dict(base=level(4.), uniform=level(4.-.05*z), exchange=level(4.),
                      repair=level(4.-.08*z))
        contrasts = {}
        for name in t.CONTROL:
            gain = levels[name]["mean"] - levels["repair"]["mean"]
            contrasts[name] = dict(**level(gain), band95=[gain, gain], median=gain,
                                   trimmed=gain, excluded=3 if z else 0,
                                   better=20 if z else 0, worse=0, tied=0 if z else 20)
        d["results"][slot] = dict(radius=0., levels=levels, contrasts=contrasts)
    return d, (parent, counts)


def render(data, parents, pin=None):
    raw = json.dumps(data).encode()
    with patch.object(t, "_parent", return_value=parents), \
            patch("short_report_262.evidence.payload", return_value=raw):
        return t.render(Path("generated.json"), pin or sha256(raw).hexdigest())


class Table(TestCase):
    def reject(self, entries):
        for path, replacement in entries.items():
            d, parents = example(True)
            entry = d
            *nodes, key = path.split("/")
            for part in nodes:
                entry = entry[part]
            entry[key] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                render(d, parents)

    def test_both_decisions_and_no_support(self):
        for active in (False, True):
            summary = render(*example(active))
            self.assertIn("**met**" if active else "**unmet**", summary)
            self.assertIn("3 of 3" if active else "0 of 3", summary)
            for domain in ("All", "English", "Chinese"):
                for view_name in ("intact", "exchanged"):
                    self.assertIn(f"| {domain} | {view_name} |", summary)
            self.assertIn("Joint 95%", summary)
            self.assertNotIn("generated.json", summary)

    def test_changed_identity_or_metadata(self):
        with self.assertRaises(ValueError):
            render(*example(True), pin="9"*64)
        self.reject({"implementation": "1"*64, "parent": "2"*64, "design": "3"*64,
                     "seed": 1, "select": 0, "targets": 10239, "step": 11650,
                     "bootstrap/clusters": 40, "bootstrap/draws": 1000,
                     "pairs": True, "max_error": 2e-10, "raw": []})

    def test_decision_scores_and_bands(self):
        self.reject({"criteria/all_three": False, "criteria/positive_lower": ["base"],
                     "criteria/extra": 1, "results/first/levels/base/mean": 3.5,
                     "results/all/contrasts/base/band95": [-1., 1.],
                     "results/all/contrasts/uniform/median": -0.1,
                     "results/all/contrasts/exchange/excluded": 2,
                     "results/later/contrasts/uniform/trimmed": 1.,
                     "results/all/contrasts/base/by_domain/chinese": 0.,
                     "results/all/contrasts/uniform/mean": float("nan"),
                     "results/later/levels/uniform/mean": True, "results/all/radius": .1,
                     "max_excess/uniform": .1, "max_excess/repair": .01})

    def test_reconstruction_and_support(self):
        self.reject({"activity/english/joint_active": 1, "activity/all/intact/covered": 81,
                     "activity/chinese/intact/active_pairs": 12,
                     "activity/all/intact/hypotheses": 241,
                     "activity/all/intact/distribution_changed": 41,
                     "activity/english/intact/post_update": 19,
                     "activity/english/intact/losses_base": False,
                     "activity/all/intact/wins_uniform": 35})
        d, parents = example(True)
        d["results"]["later"] = d["results"]["all"]
        with self.assertRaisesRegex(ValueError, "inconsistent first"):
            render(d, parents)
        d, parents = example(True)
        parents[1]["chinese"]["true_remote"] = 1
        with self.assertRaisesRegex(ValueError, "eligible"):
            render(d, parents)
