"""Synthetic fixtures only. No campaign directory or checkpoint is opened."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from campaign.matrix import catalog, experiment
from control_panel import verify as v
from control_panel.__main__ import build, contrast


def fixture(slot):
    name, pin = v.REQUESTS[slot]
    key = name[1:-4]
    arch = catalog("17-lexical")[key]
    recipe = dict(experiment(key, arch, "a1r1-w5")["config"], stream={}, teacher_sha256=None)
    recipe.pop("steps")
    won = int(slot in (30, 37, 38))
    routed = slot not in (34, 35, 36)
    identity = dict(
        panel=v.PANEL, tokenizer=v.TOKENIZER, decoder="ar", split="development", world=8
    )
    if slot >= 34:
        identity.update(family=arch["family"], routing_available=routed)
    link = dict(
        **identity,
        protocol="icml2027-development-linked-v1",
        bindings=v.BINDINGS,
        oracle=False,
        overall=dict(
            documents=32,
            queries=512,
            tokens=1999,
            learned=dict(exact=float(won), causal_nll=3.0 - won),
        ),
    )
    dev = dict(
        **identity,
        protocol="causal-prefix-v1",
        retrieve=True,
        span=16384,
        causal=5.0 - won,
        metrics=dict(
            short=dict(nll=5.0), long=dict(nll=5.0 - won), short_minus_full_nll=float(won)
        ),
        domains={d: dict(exact=20 * won, removed=0, net=20 * won) for d in ("english", "chinese")},
        linked=link,
    )
    receipt = dict(
        commit=v.ORIGIN, release=v.RELEASE, spec=pin, id=name, scheduler_gpu_hours=slot / 16
    )
    report = dict(
        recipe=recipe,
        params=199635840,
        source=v.TRAINERS[recipe["model"]],
        teacher_params=0,
        step=512,
        positions=268435456,
        seed=42,
        split="development",
        status="complete",
        world=8,
        checkpoint=v.sha(name.encode()),
        receipt=receipt,
        intervals=[dict(last=512, positions=268435456, development=dev)],
        profiles=[
            dict(
                profile=dict(
                    first=21,
                    last=120,
                    warmup=20,
                    measured=100,
                    width=16384,
                    training_throughput=slot * 100.0,
                )
            )
        ],
    )
    return report


def panel(slot):
    dev = fixture(slot)["intervals"][0]["development"]
    routed = dev.get("routing_available", True)
    domains = ("english", "chinese", "math", "qa")
    dev["rows"] = [
        dict(
            domain=d,
            id=i,
            suffix=i,
            source=i,
            bytes=256,
            tokens=256,
            short=dict(nll=5.0),
            long=dict(nll=dev["causal"]),
        )
        for d in domains
        for i in range(64)
    ]
    won = int(dev["linked"]["overall"]["learned"]["exact"])
    dev["trials"] = [
        dict(
            domain=d,
            id=i,
            source=i,
            span=16384,
            gap=1024,
            exact=won,
            removed=0,
            latest=0,
            unrelated=0,
            hit=1 if routed else None,
            region_hit=1 if routed else None,
        )
        for d in domains[:2]
        for i in range(20)
    ]
    docs = []
    for d in domains[:2]:
        for i in range(16):
            answers = [
                dict(
                    query=j,
                    pages=1 + i % 2,
                    tokens=4 - int(d == "english" and 16 * i + j < 49),
                    selected=0 if routed else None,
                    learned=dict(exact=won, first_nll=1.0, causal_nll=3.0 - won),
                )
                for j in range(16)
            ]
            docs.append(
                dict(
                    domain=d,
                    task=("math", "related", "span", "update")[i // 4],
                    id=i + 20,
                    fingerprint=i,
                    answers=answers,
                )
            )
    dev["linked"]["records"] = docs
    return dev


class ControlPanel(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for slot, (name, _) in v.REQUESTS.items():
            (self.root / (name + ".json")).write_bytes(v.encode(fixture(slot)))

    def run_panel(self, control, *, mismatch=False):
        def synthetic(private, reports, label, architecture):
            slot = int(label[:2])
            report = fixture(slot)
            return panel(slot), dict(
                arm=report["receipt"]["id"],
                report=v.sha(v.encode(report)),
                checkpoint=report["checkpoint"],
                screen=2,
                data=int(mismatch and slot == 34),
            )

        with patch("control_panel.__main__.verify_screen", side_effect=synthetic):
            return build(self.root, self.root, control)

    def test_partial_registry_and_unrouted(self):
        for n in range(35, 39):
            (self.root / (v.REQUESTS[n][0] + ".json")).unlink()
        packet = self.run_panel(34)
        self.assertEqual(set(packet["contrasts"]), {"29-34", "30-34"})
        stats = packet["contrasts"]["30-34"]
        for k in v.FIELDS:
            delta = -1 if k in ("long_nll", "linked_nll") else 1
            self.assertEqual(stats[k], dict(estimate=delta, ci95=[delta, delta]))
        self.assertEqual(stats["profile_rate_ratio"], 30 / 34)
        self.assertEqual(stats["scheduler_gpu_hours_delta"], -0.25)
        raw = v.encode(packet)
        self.assertEqual(v.verify(raw, self.root, v.sha(raw)), v.sha(raw))
        self.assertNotIn(b"fingerprint", raw)

    def test_independent_control_against_dense(self):
        for slot in range(35, 39):
            self.assertEqual(len(v.base(slot, self.root)["runs"]), 4)
            self.assertEqual(v.pairs(slot), [(30, slot), (29, slot), (slot, 34)])
        p = self.run_panel(38)
        self.assertEqual(p["contrasts"]["38-34"]["probe_net"]["estimate"], 1)
        self.assertEqual(p["contrasts"]["29-38"]["exact"]["estimate"], -1)
        self.assertEqual(p["contrasts"]["30-38"]["linked_nll"]["ci95"], [0, 0])
        for slot in (29, 33, 34.0, 39, True):
            with self.assertRaises(ValueError):
                v.pairs(slot)

    def test_linked_document_clustering(self):
        left, right = panel(30), panel(34)
        # Half of each four-document stratum gets every answer right.
        for i, record in enumerate(left["linked"]["records"]):
            for answer in record["answers"]:
                answer["learned"]["exact"] = i % 2
        left["linked"]["overall"]["learned"]["exact"] = 0.5
        result = contrast(left, right)["exact"]
        self.assertEqual(result["estimate"], 0.5)
        lo, hi = result["ci95"]
        self.assertLess(lo, 0.38)
        self.assertGreater(hi, 0.62)
        self.assertEqual(contrast(left, left)["exact"]["ci95"], [0, 0])

    def test_panel_identity(self):
        with self.assertRaisesRegex(ValueError, "training inputs"):
            self.run_panel(34, mismatch=True)
        a, b = panel(30), panel(34)
        b["rows"][0]["suffix"] = -1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            contrast(a, b)
        b = panel(34)
        b["linked"]["records"][0]["fingerprint"] = -1
        with self.assertRaisesRegex(ValueError, "different linked"):
            contrast(a, b)

    def test_public_reconstruction(self):
        packet = self.run_panel(34)
        expected = v.sha(v.encode(packet))
        for path, bad in [
            (("runs", "30", "report"), "0" * 64),
            (("contrasts", "30-34", "profile_rate_ratio"), 1.0),
            (("contrasts", "30-34", "scheduler_gpu_hours_delta"), 0.0),
            (("contrasts", "30-34", "long_nll", "estimate"), -2.0),
            (("contrasts", "30-34", "exact", "ci95"), [1, 0]),
            (("contrasts", "30-34", "probe_net", "ci95"), [-3, 2]),
            (("contrasts", "30-34", "probe_net", "ci95"), [False, 1]),
            (("contrasts", "30-34", "rows"), []),
        ]:
            variant = deepcopy(packet)
            cursor = variant
            for key in path[:-1]:
                cursor = cursor[key]
            cursor[path[-1]] = bad
            with self.assertRaises(ValueError):
                v.verify(v.encode(variant), self.root)
        packet["contrasts"]["30-34"]["long_nll"]["ci95"] = [-1.1, -0.9]
        with self.assertRaisesRegex(ValueError, "changed aggregate"):
            v.verify(v.encode(packet), self.root, expected)

    def test_changed_source(self):
        for key in ("recipe", "receipt", "profile", "routing", "probe"):
            r = fixture(34)
            dev = r["intervals"][0]["development"]
            if key == "recipe":
                r["recipe"]["architecture"]["decoder"] = "diffusion"
            elif key == "receipt":
                r["receipt"]["scheduler_gpu_hours"] = 0
            elif key == "profile":
                r["profiles"][0]["profile"]["last"] = 119
            elif key == "routing":
                dev["linked"]["routing_available"] = True
            else:
                dev["domains"]["english"]["removed"] = 1
            with self.assertRaises(ValueError):
                v.member(34, v.encode(r))
