"""Generated endpoints and a reduced-width F2. No checkpoint or development inputs."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from confirmation_training.binding import bind
from cycle_four_audit.tests.test_cycle_four_gate_audit import score
from donor_65.score import read
from matched_remote.tests.test_observation import fixture
from short_reader_262 import neural as n


class Receipts(TestCase):
    def setUp(self):
        def pin(i):
            return f"{i:064x}"

        boundary, chain = pin(1), pin(6)
        identity = dict(
            arm="F2",
            step=11650,
            seed=42,
            cycle=4,
            positions=n.snapshots.positions(11650),
            checkpoint=pin(7),
            source=n.snapshots.SOURCE,
            release=n.snapshots.RELEASE,
        )
        proof = dict(
            identity=identity,
            evidence=pin(15),
            decisions=list(map(pin, range(2, 7))),
            boundary=boundary,
            registration=n.eligibility.window.TICKET,
        )
        names = ("previous", "current", "development", "extra", "profile", "replay")
        public = dict(
            checkpoint=pin(7),
            reported_gate=True,
            width=262144,
            previous=11514,
            sidecars={k: pin(i + 8) for i, k in enumerate(names)},
        )
        self.parts = pin, proof, public, boundary, chain

    def test_binding(self):
        pin, proof, public, boundary, chain = self.parts
        identity = proof["identity"]
        self.assertEqual(n._bound(proof, public, boundary, chain), pin(7))
        with self.assertRaises(ValueError):
            n.inputs(None, None, boundary, boundary)
        for change in (dict(arm="H2"), dict(step=11394), dict(seed=43), dict(source=pin(9))):
            with self.assertRaises(ValueError):
                n._bound(dict(proof, identity={**identity, **change}), public, boundary, chain)
        for change in (dict(decisions=[chain]), dict(boundary=chain), dict(registration=pin(9))):
            with self.assertRaises(ValueError):
                n._bound({**proof, **change}, public, boundary, chain)
        for change in (
            dict(reported_gate=False),
            dict(previous=11520),
            dict(checkpoint=pin(0)),
            dict(sidecars=dict(public["sidecars"], extra=public["sidecars"]["development"])),
        ):
            with self.assertRaises(ValueError):
                n._bound(proof, {**public, **change}, boundary, chain)

    def test_both_reports(self):
        primary = dict(score(262144), promotion=True, hours=1.0)
        additional = score(131072)
        pin, proof, public, boundary, chain = self.parts
        public.update(bytes=17, cumulative_trainer_gpu_hours=1.0, development_nll=primary["causal"])
        reports = {
            "F2-11650.json": (public, boundary),
            "dev-11650.json": (primary, pin(10)),
            "gate-131072-11650.json": (additional, pin(11)),
        }

        class Imaginary(type(Path())):
            def resolve(self, *, strict):
                return self

        root = Imaginary("/invented")

        def load(path, expected):
            record, key = reports[path.name]
            self.assertEqual(expected, key)
            return record, key

        def hashed(path):
            if isinstance(path, Imaginary):
                self.assertEqual(path.name, "step-011514.json")
                return pin(8)
            return n.sha(path)

        collect = bind(n._records, _load=load, sha=hashed)
        with (
            patch.object(n.eligibility, "admit", return_value=proof) as admit,
            patch.object(n.snapshots, "verify_payload", return_value=17) as verify,
        ):
            header, a, b = collect(root, boundary, chain)
            admit.assert_called_once_with(root, "F2", 11650, boundary, chain)
            verify.assert_called_once_with(
                root / "results/iterative-v4-f2-s42/step-011650.pt", pin(7)
            )
            self.assertIs(a, primary["constructed"])
            self.assertIs(b, additional["constructed"])
            self.assertEqual(
                [header[k] for k in ("checkpoint", "primary", "extra")],
                [pin(i) for i in (7, 10, 11)],
            )
            self.assertNotIn(
                primary["constructed"][0]["source"], json.dumps(header, allow_nan=False)
            )
            verify.return_value = 16
            with self.assertRaisesRegex(ValueError, "checkpoint size"):
                collect(root, boundary, chain)
        with self.assertRaises(ValueError):
            n.validate_pair(primary, dict(additional, span=65536), 262144)
        additional["constructed"][1]["suffix"] = "b" * 64
        with self.assertRaises(ValueError):
            n.validate_pair(primary, additional, 262144)

    def test_rows(self):
        rows = [dict(domain=("zh", "en")[i % 2]) for i in range(40)]
        packet = SimpleNamespace(
            rows=rows, x=(np.arange(40960, dtype="<u4") % 251).reshape(40, 1024)
        )
        groups = n.dev.language_indices(rows)
        sizes = np.ones(251, dtype=np.int32)
        ordered = packet.x[groups[0] + groups[1]]

        def report(width):
            return [
                dict(
                    domain=("english", "chinese")[i // 20],
                    id=i % 20,
                    span=width,
                    source=n.dev._digest(doc[-width:]),
                    suffix=n.dev._digest(doc[-256:]),
                    tokens=256,
                    bytes=256,
                    short=dict(nll=i + 0.5),
                    long=dict(nll=i + 0.25 + width),
                )
                for i, doc in enumerate(ordered)
            ]

        primary, extra = report(512), report(320)
        take = bind(n._rows, LONG=512, EXTRA=320, members=SimpleNamespace(TOTAL=1024))
        panels, docs, anchors = take(packet, groups, sizes, primary, extra)
        self.assertEqual(len(set(panels)), 2)
        self.assertEqual(docs, [doc[-512:].tobytes() for doc in ordered])
        self.assertEqual(anchors.dtype, np.float64)
        np.testing.assert_array_equal(anchors, np.arange(40)[:, None] + [0.5, 512.25])
        for rows, k, v in [
            (extra, "source", "a" * 64),
            (primary, "suffix", "a" * 64),
            (extra, "bytes", 255),
            (primary, "short", dict(nll=True)),
            (primary, "id", 2),
        ]:
            with patch.dict(rows[0], {k: v}), self.assertRaises(ValueError):
                take(packet, groups, sizes, primary, extra)


def tiny():
    with torch.random.fork_rng(devices=[]):
        model, x = fixture()
    ids = x[0].numpy().astype("<u4")
    ids.flags.writeable = False
    return model, ids, bind(n.measure, LONG=12288, SIZE="tiny")


def bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


class Scores(TestCase):
    @torch.inference_mode()
    def test_two_unforced_native_crops(self):
        net, ids, run = tiny()
        before = ids.tobytes()
        expected = []
        with bf16():
            for width in (4096, 12288):
                x = torch.from_numpy(ids[-width:].astype(np.int64))[None]
                _, loss, _ = read(net, x, net.commit(x[:, :-256]))
                self.assertFalse(torch.equal(loss[0], loss[1]))
                expected.append(loss[0].numpy())
            for audit in (False, True):
                with (
                    patch.object(net, "commit", wraps=net.commit) as commit,
                    patch.object(net, "logits", wraps=net.logits) as logits,
                ):
                    values = run(net, ids, audit=audit)
                self.assertEqual(
                    [args[0].size(1) for args, kwargs in commit.call_args_list], [3840, 12032]
                )
                self.assertEqual(logits.call_count, 16 if audit else 8)
                self.assertEqual(values.dtype, np.float32)
                np.testing.assert_array_equal(values, np.stack(expected))
        self.assertEqual(ids.tobytes(), before)

    @torch.inference_mode()
    def test_current_logit_and_pair_mutations(self):
        net, ids, run = tiny()
        raw = net.logits
        with bf16():
            for fault in (6, 14):
                calls = 0

                def perturbed(x):
                    nonlocal calls
                    calls += 1
                    scores = raw(x)
                    if calls == fault:
                        scores[107 - 64, 0] += 1
                    return scores

                with (
                    patch.object(net, "logits", perturbed),
                    self.assertRaisesRegex(ValueError, "causal prefix"),
                ):
                    run(net, ids, audit=True)
            reversed_order = bind(run, _ordered=lambda x, v: n._ordered(x, v).flip(-1))
            with self.assertRaisesRegex(ValueError, "crop order"):
                reversed_order(net, ids, audit=True)

    @torch.inference_mode()
    def test_reader_and_context(self):
        net, ids, run = tiny()
        with self.assertRaises(ValueError):
            run(net, ids, audit=False)
        with bf16():
            with self.assertRaises(ValueError):
                run(net, ids.astype(">u4"), audit=False)
            with self.assertRaises(ValueError):
                run(net, ids, audit=1)
            with self.assertRaises(ValueError):
                n.measure(net, ids, audit=False)
            token = n.feedback_enabled.set(False)
            try:
                with self.assertRaises(ValueError):
                    run(net, ids, audit=False)
            finally:
                n.feedback_enabled.reset(token)
