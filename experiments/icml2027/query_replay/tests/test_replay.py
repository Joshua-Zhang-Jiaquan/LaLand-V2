"""Generated reports, counts and a small production-route comparison."""

from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from query_replay import binding as b, replay


def _report(slot):
    recipe = b.recipe(slot)
    spec = {
        37: "52030b76319e5a1130f3efba24ab5865250410669dc543b1194af3a7df2b6a5a",
        38: "ed0fd531501a2f1622c57faf23ac186a2968f6f5bb692904759b140adf0c81c3",
    }
    params = {37: 199675520, 38: 199693440}[slot]
    dev = dict(
        family=recipe["architecture"]["family"],
        protocol="causal-prefix-v1",
        world=8,
        decoder="ar",
        retrieve=True,
        split="development",
        routing_available=True,
        panel="p",
        tokenizer="t",
        span=16384,
        region_metric="shortlist_induced_top4",
        linked=dict(oracle=False),
        domains={
            d: dict(candidate_hit=7, shortlist_hit=5, hit=4, region_hit=8) for d in b.LANGUAGES
        },
    )
    return dict(
        recipe=recipe,
        source=b.SOURCE,
        step=512,
        positions=268435456,
        seed=42,
        world=8,
        split="development",
        status="complete",
        params=params,
        trainable=params,
        teacher_params=0,
        checkpoint="7" * 64,
        profiles=[dict(replay={})],
        trainer_gpu_hours=2.0,
        intervals=[dict(last=512, positions=268435456, development=dev)],
        receipt=dict(commit=b.COMMIT, release=b.RELEASE, id=recipe["id"], spec=spec[slot]),
    )


def _read(slot, rec):
    raw = json.dumps(rec).encode()
    return b.report(slot, raw, sha256(raw).hexdigest(), "p", "t")


class PublicInputs(unittest.TestCase):
    def test_identity(self):
        for slot in (37, 38):
            rec = _report(slot)
            self.assertEqual(_read(slot, rec)[1]["english"]["selected"], 4)
            with self.assertRaises(ValueError):
                _read(75 - slot, rec)
            with self.assertRaises(ValueError):
                b.report(slot, json.dumps(rec).encode(), "0" * 64, "p", "t")
            for key, bad in (("source", "9" * 64), ("step", 128), ("split", "other")):
                with self.assertRaises(ValueError):
                    _read(slot, dict(rec, **{key: bad}))
            with self.assertRaises(ValueError):
                _read(slot, dict(rec, recipe=dict(rec["recipe"], policy=[1, 1, 1])))
            for val in (True, 6, -1):
                rec["intervals"][0]["development"]["domains"]["english"]["hit"] = val
                with self.assertRaises(ValueError):
                    _read(slot, rec)

    def test_metadata(self):
        rec = _report(38)
        cfg = {"family": "hybrid"}
        side = dict(
            sha256=rec["checkpoint"],
            step=512,
            tokens=268435456,
            world=8,
            seed=42,
            source=b.SOURCE,
            release_sha256=b.RELEASE,
            annotations=None,
            inventory="i",
            long_dev="l",
            screen=b.BUNDLES["screen"],
            data=b.BUNDLES,
            recipe=rec["recipe"],
            config=cfg,
            replays={"0": {}},
            hours=1.8,
        )
        self.assertNotIn("sha256", b.metadata(rec, side, cfg, "i", "l"))
        for k, v in (
            ("sha256", "8" * 64),
            ("config", {}),
            ("tokens", 512),
            ("data", {}),
            ("hours", 2.1),
        ):
            with self.assertRaises(ValueError):
                b.metadata(rec, dict(side, **{k: v}), cfg, "i", "l")


class Counts(unittest.TestCase):
    def test_membership_and_order(self):
        initial = dict(candidates=(8, 22), shortlist=(22, 8), selected=(22, 8), regions=(2, 1))
        edited = dict(initial, selected=(8, 22), shortlist=(8, 22))
        event = replay._event((initial, initial, edited), 128)
        self.assertEqual(event["selected"], (True, True, True))
        self.assertEqual(event["regions"], (True, True, False))

    def test_transitions_and_hidden_divergence(self):
        changes = (
            [(True, True, False)] * 3
            + [(False, True, True)] * 9
            + [(True, False, True)] * 2
            + [(False, False, False)] * 6
        )
        rows = {d: [dict.fromkeys(b.FIELDS, v) for v in changes] for d in b.LANGUAGES}
        gpu = {d: dict.fromkeys(b.FIELDS, n) for d, n in zip(b.LANGUAGES, (4, 6), strict=True)}
        out = replay.summarize(rows, gpu)
        self.assertFalse(out["published_domain_counts_match"])
        self.assertEqual(
            out["overall"]["routes"]["selected"],
            dict(
                first=10,
                next=24,
                both=6,
                gains=18,
                losses=4,
                neither=12,
                next_changed_by_edit=22,
                published_gpu_first=10,
                cpu_minus_gpu_first=0,
            ),
        )
        rows["english"].pop()
        with self.assertRaises(ValueError):
            replay.summarize(rows, gpu)


class Generated(unittest.TestCase):
    def test_disallowed_route_changes(self):
        import torch

        intact = torch.ones(64, dtype=torch.long)
        other = torch.zeros(8, dtype=torch.long)
        for snapshots, message in (([0, 1, 2], "placeholder"), ([0, 1, 1, 2, 3, 3], "first route")):
            with (
                patch.object(replay, "_route", return_value=None),
                patch.object(replay, "_snapshot", side_effect=snapshots),
                self.assertRaisesRegex(ValueError, message),
            ):
                replay._routes(None, None, intact, other, 10)

    def test_control_prediction_agrees(self):
        import torch
        from query_timing.check import _fixture, _read as predict

        for family in ("sparse", "hybrid"):
            with self.subTest(family=family), torch.no_grad():
                model, base, keys = _fixture(family)
                inputs = base[0].clone()
                inputs[-8:] = keys[0]
                saved = inputs.clone()
                table = model.table.weight
                a, b1, changed = replay._routes(
                    table, model.hash_planes, inputs, keys[1], model.cfg.text_vocab
                )
                self.assertTrue(torch.equal(saved, inputs))
                self.assertEqual((b1["selected"][0], changed["selected"][0]), (0, 8))
                state = model.commit(inputs[None])
                for route, prefix in ((a, None), (b1, inputs.new_tensor([[3]]))):
                    _, diag = predict(model, state, prefix)
                    self.assertEqual(route, {k: tuple(diag[k][0, 0].tolist()) for k in b.FIELDS})
                with self.assertRaises(ValueError):
                    replay._routes(table, model.hash_planes, inputs, keys[0], model.cfg.text_vocab)
