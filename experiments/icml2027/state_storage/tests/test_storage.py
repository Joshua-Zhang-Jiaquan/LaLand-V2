"""Disposable generated data. No real host review, training file or device."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from confirmation_training.binding import bind
from cycle_four import replay
import state_controller as controller
from state_controller import checkpoints as cp
from state_controller.tests.test_controller import Generated, serialize
from state_loop import recipe
import state_measure as m
from state_observe import fingerprints
from state_score.tests.test_checkpoint import synthetic
from state_trial.order import Order
from training import config, store
from state_storage import callbacks, _Callbacks
from state_storage.files import Files, _json
from state_storage.validate import evidence, parent_receipt, validate


def inventory(t):
    return sha256("".join(t.releases.values()).encode()).hexdigest()


class Toy(TestCase):
    width, slot = 131072, 1

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scratch = self.root / "disposable"
        self.scratch.mkdir(0o700)
        src = self.root / "source"
        src.mkdir(0o700)
        t = self.t = Generated(width=self.width, slot=self.slot)
        n = t.start
        self.parent = src / f"step-{n:06d}.pt"
        net = t.net.module
        # Keep the synthetic plan label, sample geometry and mocked ranks. Exercise
        # the real parent metadata schema without building the 200M network.
        net.cfg = recipe.preset("D2")
        net.register_buffer("basis", torch.ones(3), persistent=False)
        t.extra.teacher = torch.nn.Linear(2, 3).eval().requires_grad_(False)
        for group in t.opt.param_groups:
            group["lr"] = t.recipe.lr(n, replay.TOKENS[n])
        t.plan["initial"] = fingerprints(net, t.opt, n, gradients=False)[0]
        meta = synthetic(n, "D2", src, t.releases, m.digest("parent release"))
        for stage in meta["replays"].values():
            for rank in stage["checks"]:
                rank["values"] = m.SAMPLE_VALUES
        raw = serialize(net, t.opt, meta)
        key = sha256(raw).hexdigest()
        self.parent.write_bytes(raw)
        side = self.parent.with_suffix(".json")
        side.write_text(json.dumps(dict(sha256=key, **meta), indent=2, sort_keys=True))
        for file in (self.parent, side):
            file.chmod(0o600)
        context = dict(
            commit=m.digest("commit"),
            release=meta["release_sha256"],
            source=meta["source"],
            prior=m.digest("prior"),
            billing=m.digest("billing"),
            teacher=m.TEACHER,
            teacher_sidecar=m.SIDECAR,
        )
        identity = dict(
            arm="D2",
            step=n,
            positions=meta["tokens"],
            seed=42,
            sha256=key,
            source=meta["source"],
            release_sha256=context["release"],
            recipe=m.digest(t.recipe.fixed()),
            teacher=m.TEACHER,
            metadata=m.digest(meta),
        )
        review = dict(
            arm="D2",
            id=t.recipe.id,
            step=n,
            status="complete",
            passed=True,
            context=m.digest(context),
            attempts=4,
            update_hours=7.0,
            scheduler_hours=9.0,
            cursor=m.digest(dict(file=self.parent.name, step=n, sha256=key)),
            positions=meta["tokens"],
            gates=dict(steps=[128, *[s for s in config.ENDS if s <= n]], chain=m.digest("chain")),
            **{k: m.digest(k) for k in ("archive", "score", "canonical", "evidence", "profile")},
        )
        t.identity.update(
            checkpoint=key,
            review=m.digest(review),
            recipe=identity["recipe"],
            config=m.digest(meta["config"]),
        )
        t._tag = m.digest(t.plan), self.slot
        t.order = Order(t.plan, self.slot, t.identity)
        self.options = dict(
            parent=self.parent,
            plan_pin=t._tag[0],
            review=review,
            context=context,
            identity=identity,
            identity_pin=m.digest(identity),
        )
        self.checked = bind(evidence, INVENTORY=inventory(t))
        self.meta = meta

    def storage(self, t):
        expected = self.checked(t, **self.options)
        return _Callbacks(
            t,
            Files(self.parent, self.scratch),
            expected,
            self.options["identity"],
            self.options["review"],
        )

    def run_mode(self, t, io):
        def restored(*args):
            values = [p.grad for p in t.net.parameters()]
            key, meta = io.restore(*args)
            self.assertTrue(
                all(p.grad is grad for p, grad in zip(t.net.parameters(), values, strict=True))
            )
            t.current = meta["step"]
            self.assertTrue(
                all(g["lr"] == t.recipe.lr(t.current, meta["tokens"]) for g in t.opt.param_groups)
            )
            return key, meta

        drive = bind(controller._drive, Trace=t.trace)
        with t._action():
            return drive(t, t.packet, restored, io.save)

    def first(self, io):
        t = self.t
        return io.restore("parent", t.net.module, t.opt, cp.parent(t), t.identity["checkpoint"])


class Integration(Toy):
    def test_disposable_controller(self):
        t = self.t
        public = dict(self.options)
        public["parent_identity"] = public.pop("identity")
        with self.assertRaisesRegex(ValueError, "worker trial"):
            callbacks(t, scratch=self.scratch, **public)
        io = self.storage(t)
        body, audit = self.run_mode(t, io)
        self.assertEqual(body["loaded"], [t.identity["checkpoint"]] * 2)
        self.assertEqual(audit["parent_meta_sha256"], m.digest(self.meta))
        self.assertEqual(len(body["events"]), 123)
        self.assertEqual(body["events"][-1]["step"], t.start + 120)
        self.assertEqual({p.name for p in self.scratch.iterdir()}, {"credit"})
        out = self.scratch / "credit"
        self.assertEqual({p.name for p in out.iterdir()}, {"first.pt", "first.json"})
        self.assertEqual(out.stat().st_mode & 0o777, 0o700)
        self.assertTrue(all(p.stat().st_mode & 0o777 == 0o600 for p in out.iterdir()))
        private = out / "first.pt"
        key = sha256(private.read_bytes()).hexdigest()
        self.assertEqual(body["snapshot"]["saved"], key)
        self.assertEqual(body["snapshot"]["loaded"], key)
        payload = torch.load(private, map_location="cpu", weights_only=True)
        self.assertEqual(set(payload), {"model", "optimizer", "meta"})
        self.assertEqual(set(payload["model"]), set(t.net.module.state_dict()))
        self.assertNotIn("basis", payload["model"])
        self.assertEqual(payload["meta"], audit["snapshot_meta"])
        self.assertEqual(payload["meta"]["credit"], m.digest(body["events"][2]))
        self.assertEqual(sha256(self.parent.read_bytes()).hexdigest(), t.identity["checkpoint"])
        self.assertFalse(list(self.root.rglob("latest.json")))
        with self.assertRaises(ValueError):
            Files(self.parent, self.scratch)

    def test_rank_zero_writes_once_and_peer_reads_same_snapshot(self):
        # Pause the mock peer at its save fence. Run the writer there, then
        # deliver the real saved pin to the peer through the synthetic barrier.
        t = self.t
        peer = deepcopy(t)
        peer.rank = 5
        io, other = self.storage(t), self.storage(peer)
        barrier = peer._boundary
        witnessed = []

        def gather(tag, observe, *, same=True):
            if tag != "write-snapshot":
                return barrier(tag, observe, same=same)
            self.assertIsNone(observe())
            body, _ = self.run_mode(t, io)
            witnessed.append(body["snapshot"])
            return [body["snapshot"]["saved"]] + [None] * 7

        peer._boundary = gather
        with patch.object(other, "save", side_effect=AssertionError("peer tried to write")):
            body, _ = self.run_mode(peer, other)
        self.assertEqual([body["snapshot"]], witnessed)
        self.assertTrue(
            all(
                torch.equal(x, y)
                for x, y in zip(t.net.parameters(), peer.net.parameters(), strict=True)
            )
        )

    def test_corrupt_publication_readback(self):
        t = self.t
        io = self.storage(t)
        with patch.object(io.files, "publish", side_effect=self._damaged_write(io.files.publish)):
            with self.assertRaisesRegex(ValueError, "payload digest"):
                self.run_mode(t, io)
        self.assertTrue(t.failed)
        self.assertFalse(t.order.record["snapshot"])
        self.assertFalse(list(self.root.rglob("latest.json")))

    def _damaged_write(self, write):
        def submit(payload):
            key = write(payload)
            out = self.scratch / "credit" / "first.pt"
            raw = out.read_bytes()
            out.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            return key

        return submit

    def test_stale_snapshot_after_readback(self):
        io = self.storage(self.t)
        write = io.save

        def damage(*args):
            result = write(*args)
            path = self.scratch / "credit" / "first.pt"
            path.write_bytes(path.read_bytes()[:-1])
            return result

        with patch.object(io, "save", side_effect=damage):
            with self.assertRaisesRegex(ValueError, "payload digest"):
                self.run_mode(self.t, io)
        self.assertTrue(self.t.failed)
        self.assertEqual(set(self.t.order.record["snapshot"]), {"saved"})

    def test_changed_gradient_is_not_written(self):
        io = self.storage(self.t)
        write = io.save

        def damage(*args):
            self.t.net.module[0].grad[0, 0].add_(0.1)
            return write(*args)

        with patch.object(io, "save", side_effect=damage):
            with self.assertRaisesRegex(ValueError, "clipped gradient"):
                self.run_mode(self.t, io)
        self.assertTrue(self.t.failed)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_altered_first_packet_is_rejected_before_save(self):
        io = self.storage(self.t)
        write = io.save

        def damage(*args):
            self.t.order.events[2]["begin"] = 16
            return write(*args)

        with patch.object(io, "save", side_effect=damage):
            with self.assertRaisesRegex(ValueError, "first-credit packet"):
                self.run_mode(self.t, io)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_failed_sync_quarantines_partial(self):
        io = self.storage(self.t)
        with patch("state_storage.files.os.fsync", side_effect=OSError("sync failed")):
            with self.assertRaisesRegex(OSError, "sync failed"):
                self.run_mode(self.t, io)
        self.assertTrue(self.t.failed)
        self.assertFalse((self.scratch / "credit").exists())
        with self.assertRaises(ValueError):
            Files(self.parent, self.scratch)


class Middle(Toy):
    width, slot = 262144, 0

    def test_all_arm_schemas_at_the_middle_boundary(self):
        session = self.storage(self.t)
        actual, meta = self.first(session)
        self.assertEqual((actual, meta), (self.t.identity["checkpoint"], self.meta))
        for arm in recipe.ROSTER:
            identity = dict(session.parent, arm=arm)
            fixture = SimpleNamespace(
                files=session.files, parent=identity, hours=session.hours, releases=session.releases
            )
            record = synthetic(
                self.t.start, arm, self.root, session.releases, identity["release_sha256"]
            )
            for stage in record["replays"].values():
                for rank in stage["checks"]:
                    rank["values"] = m.SAMPLE_VALUES
            parent_receipt(fixture, record)
            record["recipe"]["teacher_sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                parent_receipt(fixture, record)


class Native(Toy):
    width, slot = 524288, 0

    def test_third_boundary_and_original_restore(self):
        t = self.t
        body, audit = self.run_mode(t, self.storage(t))
        self.assertEqual(body["mode"], "native")
        expected = audit["snapshot_meta"]
        t.opt.zero_grad(set_to_none=True)
        result = store.restore(
            self.scratch / "credit" / "first.pt",
            t.net.module,
            t.opt,
            expected,
            body["snapshot"]["saved"],
        )
        self.assertEqual(result, expected)
        live, _ = fingerprints(t.net.module, t.opt, t.start + 1, gradients=False)
        self.assertEqual(live, body["snapshot"]["restored"])


class Faults(Toy):
    def test_registered_metadata_and_packet_cursor(self):
        io = self.storage(self.t)
        parent_receipt(io, self.meta)
        for change in (
            dict(data={}),
            dict(tokens=self.meta["tokens"] + 1),
            dict(replays={}),
            dict(blocked=self.t.start),
            dict(hours=9.1),
        ):
            with self.assertRaises(ValueError):
                parent_receipt(io, dict(self.meta, **change))

    def test_unverified_inputs(self):
        p = self.options
        identity = p["identity"]
        for change in (
            dict(plan_pin="a" * 64),
            dict(identity_pin="b" * 64),
            dict(parent=self.parent.with_name("step-011394.pt")),
            dict(review=dict(p["review"], passed=False)),
            dict(context=dict(p["context"], teacher=m.digest("other"))),
        ):
            with self.assertRaises(ValueError):
                self.checked(self.t, **{**p, **change})
        bad = dict(identity, sha256=m.digest("different parent"))
        with self.assertRaises(ValueError):
            self.checked(self.t, **{**p, "identity": bad, "identity_pin": m.digest(bad)})
        self.t.releases["screen"] = "f" * 64
        with self.assertRaises(ValueError):
            self.storage(self.t)

    def test_permissions_overlaps_and_aliases(self):
        source = self.parent.parent
        alias = self.root / "alias"
        alias.symlink_to(self.scratch)
        for path in (alias, source, self.root):
            with self.assertRaises(ValueError):
                Files(self.parent, path)
        self.scratch.chmod(0o755)
        with self.assertRaises(ValueError):
            Files(self.parent, self.scratch)
        self.scratch.chmod(0o700)
        self.parent.chmod(0o640)
        with self.assertRaises(ValueError):
            self.storage(self.t)
        self.parent.chmod(0o600)
        (self.root / "second-link").hardlink_to(self.parent)
        with self.assertRaises(ValueError):
            self.storage(self.t)

    def test_nonempty_and_redirected_scratch(self):
        io = self.storage(self.t)
        previous = self.root / "replaced"
        self.scratch.rename(previous)
        self.scratch.mkdir(0o700)
        with self.assertRaises(ValueError):
            self.first(io)
        (self.scratch / "unrelated").write_bytes(b"private")
        with self.assertRaises(ValueError):
            self.storage(self.t)
        self.assertEqual((self.scratch / "unrelated").read_bytes(), b"private")

    def test_damaged_or_unsealed_parent(self):
        raw = self.parent.read_bytes()
        self.parent.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError, "payload digest"):
            self.first(self.storage(self.t))
        self.parent.write_bytes(raw)
        side = self.parent.with_suffix(".json")
        original = side.read_bytes()
        for content in (
            original + b" ",
            b'{"step":10882,' + original[1:],
            _json(dict(self.meta, tokens=0), self.t.identity["checkpoint"]),
        ):
            side.write_bytes(content)
            with self.assertRaises(ValueError):
                self.first(self.storage(self.t))
        side.write_bytes(original)
        io = self.storage(self.t)
        self.parent.unlink()
        self.parent.symlink_to(side)
        with self.assertRaises(ValueError):
            self.first(io)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_wrong_request_poisons_transport(self):
        t = self.t
        io = self.storage(t)
        with self.assertRaises(ValueError):
            io.restore(
                "parent",
                t.net.module,
                t.opt,
                dict(cp.parent(t), tokens=0),
                t.identity["checkpoint"],
            )
        with self.assertRaisesRegex(ValueError, "order"):
            self.first(io)
        with self.assertRaisesRegex(ValueError, "order"):
            self.storage(t).save(t.net.module, t.opt, {})
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_teacher_alias_and_nonpersistent_state(self):
        t = self.t
        net = t.net.module
        net.basis[0].add_(1)
        with self.assertRaisesRegex(ValueError, "recorded update"):
            self.first(self.storage(t))
        net.basis[0].sub_(1)
        net.register_buffer("forbidden", t.extra.teacher.weight.detach())
        with self.assertRaisesRegex(ValueError, "foreign or shared"):
            self.first(self.storage(t))

    def test_mapped_payload_schema(self):
        t = self.t

        def check(raw):
            validate(raw, t.net.module, t.opt, t.recipe, t.plan["initial"])

        data = torch.load(self.parent, map_location="cpu", weights_only=True)
        check(data)
        for mutate in (
            lambda d: d["model"].update(teacher=torch.tensor(1.0)),
            lambda d: d["model"]["0"].add_(1),
            lambda d: d["optimizer"]["state"][0]["exp_avg"].fill_(float("nan")),
            lambda d: d["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1.0),
            lambda d: d["optimizer"]["state"][0]["step"].add_(1),
            lambda d: d["optimizer"]["state"][0].update(extra=torch.ones(1)),
            lambda d: d["optimizer"]["param_groups"][0].update(lr=0.001),
            lambda d: d["optimizer"]["param_groups"][0]["params"].reverse(),
        ):
            altered = deepcopy(data)
            mutate(altered)
            with self.assertRaises(ValueError):
                check(altered)
