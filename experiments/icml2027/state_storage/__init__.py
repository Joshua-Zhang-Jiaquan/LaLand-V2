"""Rank-local private checkpoint callbacks. This package has no dispatch or packet access."""

from contextlib import contextmanager
from copy import deepcopy

import torch

import state_measure as m
from cycle_four import replay
from state_observe import fingerprints
from state_trial import Trial, _teacher
from vocab_qualify.protocol import check, pin
from .files import Files
from .validate import evidence, isolate, parent_receipt, validate

__all__ = ["callbacks"]


def callbacks(trial, *, parent, scratch, plan_pin, review, context, parent_identity, identity_pin):
    """Bind one fresh worker rank to previously witnessed inputs. See README for the host pins."""
    check(
        type(trial) is Trial
        and trial.plan["kind"] == "worker"
        and not trial.failed
        and trial._student is trial.net.module
        and sum(p.numel() for p in trial._student.parameters()) == m.PARAMS
        and sum(p.numel() for p in trial._student.parameters() if p.requires_grad) == m.TRAINABLE
        and _teacher(trial.extra.teacher, trial.device) == trial._versions,
        "fresh worker trial and verified teacher required",
    )
    expected = evidence(trial, parent, plan_pin, review, context, parent_identity, identity_pin)
    return _Callbacks(trial, Files(parent, scratch), expected, parent_identity, review)


class _Callbacks:
    def __init__(self, t, files, expected, identity, review):
        self.files = files
        self.trial = t
        self.parent = deepcopy(identity)
        self.hours = (review["update_hours"], review["scheduler_hours"])
        self.expected = deepcopy(expected)
        self.releases = dict(t.releases)
        self.student, self.opt, self.teacher = t.net.module, t.opt, t.extra.teacher
        self.rank, self.tag, self.mode = t.rank, t._tag, t.mode
        check(type(self.rank) is int and 0 <= self.rank < m.WORLD, "wrong rank")
        self.steps = [("parent", 0), ("parent", 2)]
        if self.rank == 0:
            self.steps.append(("save", 3))
        self.steps.append(("snapshot", 4))

    @contextmanager
    def _stage(self, role, student, opt):
        # On any error leave the adapter unusable. The controller aborts its trial.
        t = self.trial
        steps, self.steps = self.steps, []
        check(
            steps
            and steps[0] == (role, len(t.order.events))
            and t.order.next == ("save" if role == "save" else "load")
            and not t.failed
            and self.rank == t.rank
            and self.tag == t._tag
            and self.tag[0] == m.digest(t.plan)
            and self.mode == t.mode
            and m._same(t.identity, t.plan["identity"])
            and self.releases == t.releases
            and student is self.student is t.net.module
            and opt is self.opt is t.opt
            and self.teacher is t.extra.teacher,
            "invalid checkpoint order, owner or trial",
        )
        yield isolate(student, opt, self.teacher)
        self.steps = steps[1:]

    def _snapshot(self):
        event = self.trial.order.events[2]
        step = self.parent["step"] + 1
        at = self.trial.schedule[0][0]
        check(
            at.release == self.releases[f"part-{step:05d}"]
            and at.fields() == [step, replay.TOKENS[step], step, 0]
            and event["kind"] == "credit"
            and m._same(
                [
                    event[k]
                    for k in ("step", "tokens", "packet", "begin", "width", "batch", "packed")
                ],
                [*at.fields(), at.width, 16, None],
            ),
            "wrong first-credit packet",
        )
        m._state(event["state"], step, True)
        meta = dict(
            kind="state-disposable-v1",
            mode=self.mode,
            plan=self.tag[0],
            parent=self.parent["sha256"],
            step=step,
            tokens=replay.TOKENS[step],
            credit=m.digest(event),
        )
        return meta, event["state"]

    @torch.no_grad()
    def restore(self, role, student, opt, expected, sha256):
        with self._stage(role, student, opt):
            if role == "parent":
                state = self.trial.plan["initial"]
                metadata = self.parent["metadata"]
                check(
                    sha256 == self.parent["sha256"] and m._same(expected, self.expected),
                    "different parent request",
                )
            else:
                meta, state = self._snapshot()
                metadata = m.digest(meta)
                check(
                    role == "snapshot"
                    and pin(sha256)
                    and sha256 == self.trial.order.record["snapshot"]["saved"]
                    and sha256 != self.parent["sha256"]
                    and m._same(expected, meta),
                    "different snapshot request",
                )
            with self.files.read(role, sha256, metadata) as (actual, payload):
                meta = payload["meta"]
                check(m._same({k: meta[k] for k in expected}, expected), "wrong training lineage")
                if role == "parent":
                    parent_receipt(self, meta)
                validate(payload, student, opt, self.trial.recipe, state)
                student.load_state_dict(payload["model"], strict=True)
                opt.load_state_dict(payload["optimizer"])
                # Trial.loaded clears stale gradients and observes the restored groups.
                return actual, meta

    @torch.no_grad()
    def save(self, student, opt, meta):
        with self._stage("save", student, opt) as (weights, adam):
            expected, state = self._snapshot()
            check(m._same(meta, expected), "wrong disposable metadata")
            # Require the actual first credit before exposing any bytes, then let the
            # controller repeat its independent resident witness after the write.
            live, sample = fingerprints(student, opt, expected["step"], gradients=True)
            check(
                m._same(live, state)
                and sample == self.trial.order.events[2]["workers"][0]["sample"],
                "stale student, optimizer or clipped gradient",
            )
            written = self.files.publish(dict(model=weights, optimizer=adam, meta=expected))
            with self.files.read("snapshot", written, m.digest(expected)) as (actual, payload):
                validate(payload, student, opt, self.trial.recipe, state)
                return actual, payload["meta"]
