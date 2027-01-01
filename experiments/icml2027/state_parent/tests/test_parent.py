"""Small synthetic parent, fresh AdamW, real tiny teacher. No hardware or allocation."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

import architecture
from campaign import matrix
from confirmation_training.binding import bind
from cycle_four import replay
from state_controller.tests.test_controller import Generated
from state_loop import model, recipe
import state_measure as m
from state_observe import fingerprints, teacher_hash
import state_parent
from state_score.tests.test_checkpoint import synthetic
from state_storage import _Callbacks
from state_storage.files import Files, _json
from state_storage.validate import evidence
from state_trial.order import Order
from training import config


def save(path, obj):
    torch.save(obj, path)
    key = sha256(path.read_bytes()).hexdigest()
    side = path.with_suffix(".json")
    side.write_bytes(_json(obj["meta"], key))
    for item in path, side:
        item.chmod(0o600)
    return key, sha256(side.read_bytes()).hexdigest()


class Basis(TestCase):
    def test_native_tiny_builders(self):
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            seen = set()
            for arm in model.ARMS:
                student = model.make(arm, "tiny")
                self.assertNotIn("refiner.target_basis", student.state_dict())
                seen.add(state_parent._basis(student, dict(d_model=32, latent=8)))
            self.assertEqual(len(seen), 1)


class Parent(TestCase):
    width = 131072

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        self.parent = root / "student" / f"step-{m.START[self.width]:06d}.pt"
        self.teacher = root / "teacher" / Path(matrix.TEACHER).name
        for path in self.parent, self.teacher:
            path.parent.mkdir(mode=0o700)
        cfg = architecture.preset("tiny")
        teacher = architecture.build_model(cfg).eval().requires_grad_(False)
        self.frozen = teacher_hash(teacher)
        self.teacher_model = teacher
        target = dict(
            inventory=config.INVENTORY,
            long_dev=config.LONG_DEV,
            seed=42,
            world=8,
            step=128,
            recipe=dict(id="obj-a1r1-s42", model="research"),
            config=asdict(cfg),
        )
        teacher_pin, side = save(self.teacher, dict(model=teacher.state_dict(), meta=target))
        # Only the generated test accepts these hashes and reduced inventories.
        self.enterContext(patch.object(matrix, "TEACHER_DIGEST", teacher_pin))
        self.enterContext(patch.multiple(m, TEACHER=teacher_pin, SIDECAR=side))
        t = self.t = Generated(width=self.width)
        student = t.net.module
        student.cfg = model.preset("D2", "tiny")
        student.refiner = torch.nn.Module()
        basis = torch.randn(32, 8, generator=torch.Generator().manual_seed(7489))
        student.refiner.register_buffer(
            "target_basis", torch.nn.functional.normalize(basis, dim=0), persistent=False
        )
        student.register_buffer("persistent", torch.tensor([1.0]))
        for group in t.opt.param_groups:
            group["lr"] = t.recipe.lr(t.start, replay.TOKENS[t.start])
        self.enterContext(
            patch.object(recipe, "preset", side_effect=lambda arm: model.preset(arm, "tiny"))
        )
        self.enterContext(patch.object(recipe, "make", side_effect=self.empty))
        original = m.spec
        self.enterContext(
            patch.object(
                m,
                "spec",
                side_effect=lambda arm, width: dict(
                    original(arm, width),
                    d_model=32,
                    latent=8,
                    params=sum(p.numel() for p in student.parameters()),
                    trainable=sum(p.numel() for p in student.parameters()),
                    teacher_params=sum(p.numel() for p in teacher.parameters()),
                ),
            )
        )
        self.inventory = sha256("".join(t.releases.values()).encode()).hexdigest()
        self.enterContext(
            patch.object(
                state_parent,
                "_inventory",
                bind(
                    state_parent._inventory,
                    config=SimpleNamespace(INVENTORY=self.inventory),
                ),
            )
        )
        meta = synthetic(t.start, "D2", root, t.releases, m.digest("release"))
        for stage in meta["replays"].values():
            for rank in stage["checks"]:
                rank["values"] = m.SAMPLE_VALUES
        self.obj = dict(meta=meta, model=student.state_dict(), optimizer=t.opt.state_dict())
        self.context = dict(
            commit=m.digest("commit"),
            release=meta["release_sha256"],
            source=meta["source"],
            prior=m.digest("prior"),
            billing=m.digest("charges"),
            teacher=teacher_pin,
            teacher_sidecar=side,
        )
        self.p = dict(
            arm="D2",
            seed=42,
            positions=meta["tokens"],
            step=t.start,
            teacher=teacher_pin,
            recipe=m.digest(t.recipe.fixed()),
            source=meta["source"],
            release_sha256=self.context["release"],
        )
        self.review = dict(
            arm="D2",
            id=t.recipe.id,
            positions=meta["tokens"],
            step=t.start,
            passed=True,
            status="complete",
            attempts=4,
            update_hours=7.0,
            scheduler_hours=9.0,
            context=m.digest(self.context),
            gates=dict(
                steps=[128, *(k for k in config.ENDS if k <= t.start)], chain=m.digest("chain")
            ),
            **{k: m.digest(k) for k in ("archive", "profile", "score", "canonical", "evidence")},
        )
        self.repin()

    def empty(self, arm):
        result = deepcopy(self.t.net.module)
        with torch.no_grad():
            for p in result.parameters():
                p.zero_()
        result.persistent.zero_()
        return result

    def repin(self):
        key, _ = save(self.parent, self.obj)
        self.p.update(sha256=key, metadata=m.digest(self.obj["meta"]))
        self.review["cursor"] = m.digest(dict(step=self.t.start, file=self.parent.name, sha256=key))
        self.args = dict(
            parent=self.parent,
            teacher=self.teacher,
            arm="D2",
            width=self.width,
            releases=self.t.releases,
            context=self.context,
            parent_identity=self.p,
            identity_pin=m.digest(self.p),
            review=self.review,
            review_pin=m.digest(self.review),
        )

    def test_downstream_parent_load(self):
        t = self.t
        state = fingerprints(t.net.module, t.opt, t.start, gradients=False)[0]
        before = torch.get_rng_state()
        w = state_parent.witness(**self.args)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(w["initial"], state)
        self.assertEqual(w["identity"]["teacher_state"], self.frozen)
        self.assertEqual(w["parent_identity_sha256"], m.digest(self.p))
        self.assertNotIn("refiner.target_basis", self.obj["model"])
        self.assertEqual(len(w["target_basis_sha256"]), 64)
        json.dumps(w, allow_nan=False)
        # Hand the new commitments to the generated controller, with its original mock devices.
        t.plan["initial"] = w["initial"]
        t.identity.update(w["identity"])
        t.spec = t.identity["spec"]
        t._tag = (m.digest(t.plan), 0)
        t.order = Order(t.plan, 0, t.identity)
        check = bind(evidence, INVENTORY=self.inventory)
        expected = check(
            t, self.parent, t._tag[0], self.review, self.context, self.p, m.digest(self.p)
        )
        scratch = self.parent.parents[1] / "scratch"
        scratch.mkdir(0o700)
        t.extra.teacher = self.teacher_model
        io = _Callbacks(t, Files(self.parent, scratch), expected, self.p, self.review)
        t.advance()
        sha, _ = io.restore("parent", t.net.module, t.opt, expected, self.p["sha256"])
        t.loaded(sha)
        self.assertEqual(t.order.record["initial"], w["initial"])
        self.assertFalse(list(scratch.iterdir()))

    def test_lineage(self):
        bad = m.digest("other")
        for changed in (
            dict(review_pin=bad),
            dict(identity_pin=bad),
            dict(context=dict(self.context, prior=bad)),
            dict(arm="P1"),
            dict(width=262144),
            dict(width=True),
            dict(width=float(self.width)),
            dict(releases=dict(self.t.releases, screen=bad)),
        ):
            with self.subTest(keys=list(changed)), self.assertRaises(ValueError):
                state_parent.witness(**{**self.args, **changed})
        for field in (
            dict(cursor=bad),
            dict(status="paused"),
            dict(passed=1),
            dict(gates=dict(self.review["gates"], steps=[128])),
        ):
            review = dict(self.review, **field)
            with self.subTest(keys=list(field)), self.assertRaises(ValueError):
                state_parent.witness(**dict(self.args, review=review, review_pin=m.digest(review)))

    def test_untrusted_files(self):
        for path in self.teacher, self.parent:
            for file in path, path.with_suffix(".json"):
                old = file.read_bytes()
                file.write_bytes(old + b" ")
                with self.subTest(file=file.name), self.assertRaises(ValueError):
                    state_parent.witness(**self.args)
                file.write_bytes(old)
        self.teacher.chmod(0o644)
        with self.assertRaises(ValueError):
            state_parent.witness(**self.args)

    def test_redirected_inputs(self):
        redirected = self.parent.parents[1] / "redirected"
        redirected.symlink_to(self.parent.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            state_parent.witness(**dict(self.args, parent=redirected / self.parent.name))
        (self.teacher.parent / "unexpected").touch()
        with self.assertRaises(ValueError):
            state_parent.witness(**self.args)

    def test_bad_derived_basis(self):
        self.t.net.module.refiner.target_basis[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "nonpersistent"):
            state_parent.witness(**self.args)

    def test_advanced_lr(self):
        step = self.t.start + 1
        self.obj["optimizer"]["param_groups"][0]["lr"] = self.t.recipe.lr(step, replay.TOKENS[step])
        self.repin()
        with self.assertRaisesRegex(ValueError, "checkpoint state"):
            state_parent.witness(**self.args)

    def test_bad_raw_dtype_even_if_implicitly_castable(self):
        self.obj["model"]["persistent"] = self.obj["model"]["persistent"].double()
        self.repin()
        with self.assertRaisesRegex(ValueError, "inventory"):
            state_parent.witness(**self.args)

    def test_bad_counter(self):
        self.obj["optimizer"]["state"][0]["step"].sub_(1)
        self.repin()
        with self.assertRaisesRegex(ValueError, "restored weights"):
            state_parent.witness(**self.args)
