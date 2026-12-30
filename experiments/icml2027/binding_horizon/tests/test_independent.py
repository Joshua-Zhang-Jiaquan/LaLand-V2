"""Synthetic packet checks. No model, weights, development data or prompts."""

import copy
import json
import unittest

import numpy as np

from binding_horizon.independent import census, verify


def _answer(distances, item, *, stale=False, short=False):
    arms = {}
    for arm in ("FF", "RF", "FR", "RR"):
        phase = item % 4
        hits = len(distances) if phase == 0 else int(phase == 1 and len(distances) == 2)
        far = sum(d > 4064 for d in distances)
        slots = far if not phase else int(phase == 1)
        if arm.endswith("R"):
            slots = 0
            hits = min(hits, len(distances) - far)
        arms[arm] = dict(
            first=int(phase == 1),
            exact=int(hits > 0 and phase == 0),
            selected=hits,
            far_slots=slots,
            causal_nll=5.0 if short else 1.0,
        )
        if stale:
            arms[arm]["stale"] = int(phase == 1)
    return dict(tokens=3 if short else 4, distances=distances, arms=arms)


def _packet():
    records = []
    for lang in ("english", "chinese"):
        for doc in range(20, 36):
            task = ("span", "related", "math", "update")[doc % 4]
            answers = [
                _answer(
                    [4128, 8192] if task in ("math", "related") else [4128],
                    i,
                    stale=task == "update",
                    short=task == "math" and i % 4 == 0,
                )
                for i in range(16)
            ]
            records.append(dict(kind="linked", language=lang, id=doc, task=task, answers=answers))
    for lang in ("english", "chinese"):
        for doc in range(20):
            depth = 4064 + doc % 2
            answers = [
                _answer([depth], 0),
                _answer([], 0),
                _answer([128], 1, stale=True),
                _answer([256], 0),
                _answer([depth - 1], 0),
                _answer([depth], 0),
            ]
            records.append(
                dict(kind="single", language=lang, task="single", id=doc, answers=answers)
            )
    return records


def _fixed(delta):
    return dict(
        gains=512 if delta > 0 else 0,
        losses=512 if delta < 0 else 0,
        ties=512 if delta == 0 else 0,
        n=512,
        estimate=float(delta),
        ci95=[float(delta)] * 2,
        sign={-1: "negative", 0: "unresolved", 1: "positive"}[delta],
    )


class Reference(unittest.TestCase):
    def test_signed_extremes_and_ties(self):
        packet = _packet()
        self.assertIs(verify(packet, _fixed(0)), True)
        for delta in (1, -1):
            for doc in packet[:32]:
                for item in doc["answers"]:
                    for arm in ("RF", "FF"):
                        row = item["arms"][arm]
                        row["exact"] = int((arm == "RF") == (delta > 0))
                        if "stale" in row:
                            row["stale"] = 0
            self.assertIs(verify(packet, _fixed(delta)), True)
            with self.assertRaises(ValueError):
                verify(packet, _fixed(-delta))

    def test_cluster_resampling(self):
        packet = _packet()
        # Each stratum has four different documents. Use draw multiplicities
        # with NumPy's percentile implementation as a second calculation.
        successes = np.empty((8, 4), dtype=int)
        for index, doc in enumerate(packet[:32]):
            group = index // 16 * 4 + index % 4
            rep = index % 16 // 4
            n = (group * 5 + rep * (group + 1)) % 17
            successes[group, rep] = n
            for i, item in enumerate(doc["answers"]):
                arms = item["arms"]
                arms["RF"]["exact"] = int(i < n)
                arms["FF"]["exact"] = int(i >= n)
                for arm in ("RF", "FF"):
                    if "stale" in arms[arm]:
                        arms[arm]["stale"] = 0

        draws = np.random.default_rng(20261230).integers(0, 4, size=(10000, 8, 4))
        distribution = sum((draws == i).sum(axis=2) @ successes[:, i] for i in range(4))
        endpoints = np.percentile(distribution / 256 - 1, [2.5, 97.5]).tolist()
        count = int(successes.sum())
        primary = dict(
            gains=count,
            losses=512 - count,
            ties=0,
            n=512,
            estimate=count / 256 - 1,
            ci95=endpoints,
            sign=(
                "positive" if endpoints[0] > 0 else "negative" if endpoints[1] < 0 else "unresolved"
            ),
        )
        self.assertIs(verify(packet, primary), True)
        for wrong in (
            dict(gains=count + 1, losses=511 - count),
            dict(ties=False),
            dict(n=511),
            dict(estimate=primary["estimate"] + 1 / 512),
            dict(ci95=[endpoints[0] - 1 / 512, endpoints[1]]),
            dict(ci95=[float("nan"), endpoints[1]]),
            dict(sign="positive" if primary["sign"] != "positive" else "negative"),
            dict(extra=0),
        ):
            with self.subTest(field=tuple(wrong)), self.assertRaises(ValueError):
                verify(packet, {**primary, **wrong})

    def test_zero_endpoint_requires_unresolved(self):
        packet = _packet()
        packet[0]["answers"][2]["arms"]["RF"]["exact"] = 1
        # Exactly one document can gain one. The bootstrap gain count is
        # Binomial(4, 1/4) with central 95% endpoints of zero and three.
        primary = {
            **_fixed(0),
            "gains": 1,
            "ties": 511,
            "estimate": 1 / 512,
            "ci95": [0.0, 3 / 512],
        }
        self.assertIs(verify(packet, primary), True)
        with self.assertRaises(ValueError):
            verify(packet, {**primary, "sign": "positive"})

    def test_coverage_and_weighted_loss(self):
        packet = _packet()
        before = copy.deepcopy(packet)
        report = census(packet)
        self.assertEqual(packet, before)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        linked = report["linked"]
        view = linked["overall"]
        all_rows = view["all"]
        self.assertEqual(all_rows["queries"], 512)
        self.assertEqual(all_rows["required_pages"], 768)
        self.assertEqual(all_rows["far_required_pages"], 768)
        self.assertEqual((all_rows["min_distance"], all_rows["max_distance"]), (4128, 8192))
        self.assertEqual(all_rows["stale_queries"], 128)
        self.assertEqual(all_rows["arms"]["FF"]["stale"], 32)
        self.assertEqual(all_rows["arms"]["FF"]["selected"], 256)
        self.assertEqual(all_rows["arms"]["FF"]["complete"], 128)
        self.assertEqual(view["ff_complete"]["queries"], 128)
        self.assertEqual(view["ff_incomplete"]["queries"], 384)
        self.assertEqual(view["ff_far"]["queries"], 256)
        self.assertEqual(view["ff_recent"]["queries"], 256)
        self.assertEqual(view["ff_far"]["arms"]["FF"]["exact"], 128)
        self.assertEqual(view["ff_far"]["arms"]["FR"]["exact"], 0)
        self.assertEqual(view["ff_complete"]["arms"]["FF"]["first"], 0)
        for arm in ("FR", "RR"):
            self.assertEqual(all_rows["arms"][arm]["selected"], 0)
            self.assertEqual(all_rows["arms"][arm]["complete"], 0)
        for language in linked["languages"].values():
            self.assertEqual(language["all"]["queries"], 256)
        math = linked["tasks"]["math"]["all"]
        self.assertEqual(math["queries"], 128)
        self.assertEqual(math["answer_tokens"], 480)
        self.assertEqual(math["arms"]["RF"]["causal_nll"], (96 * 5 + 384) / 480)
        self.assertIsNone(math["arms"]["FF"]["stale"])

    def test_removed_pairs_and_exact_cutoff(self):
        report = census(_packet())
        singles = report["single"]
        self.assertEqual(len(singles), 6)
        self.assertEqual(singles["original"]["all"]["arms"]["FR"]["selected"], 20)
        self.assertEqual(singles["latest"]["all"]["arms"]["FF"]["stale"], 40)
        self.assertEqual(singles["removed"]["all"]["arms"]["FF"]["complete"], 0)
        self.assertIsNone(singles["removed"]["all"]["min_distance"])
        self.assertIsNone(singles["removed"]["ff_far"]["arms"]["RR"]["causal_nll"])
        for depth, distance in (("recent", 4064), ("far", 4065)):
            paired = report["original_depth"][depth]
            self.assertEqual(paired["original"]["queries"], 20)
            self.assertEqual(paired["original"]["min_distance"], distance)
            self.assertEqual(paired["removed"]["queries"], 20)
            self.assertEqual(paired["removed"]["required_pages"], 0)

    def test_bad_packet(self):
        for mutate in (
            lambda p: p.pop(),
            lambda p: p[1].update(id=20),
            lambda p: p[16].update(language="english"),
            lambda p: p[32]["answers"].pop(),
            lambda p: p[1]["answers"][0].update(distances=[4128]),
            lambda p: p[1]["answers"][0].update(distances=[4127, 4128]),
            lambda p: p[0]["answers"][0].update(distances=[4096]),
            lambda p: p[0]["answers"][0]["arms"]["FF"].update(first=True),
            lambda p: p[1]["answers"][0]["arms"]["RF"].update(selected=1),
            lambda p: p[1]["answers"][0]["arms"]["RR"].update(far_slots=1),
            lambda p: p[2]["answers"][0]["arms"]["FR"].update(selected=1),
            lambda p: p[3]["answers"][0]["arms"]["FF"].update(stale=1),
            lambda p: p[32]["answers"][1]["arms"]["FF"].update(selected=1),
            lambda p: p[32]["answers"][2]["arms"]["RF"].pop("stale"),
            lambda p: p[-1]["answers"][3]["arms"]["RR"].update(causal_nll=float("inf")),
        ):
            packet = _packet()
            mutate(packet)
            with self.assertRaises(ValueError):
                census(packet)
            with self.assertRaises(ValueError):
                verify(packet, _fixed(0))
