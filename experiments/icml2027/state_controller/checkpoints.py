"""Read and write only through the caller's verified, rank-aware checkpoint transport."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from cycle_four import replay
import state_measure as m
import state_observe as obs
from training import config, train
from vocab_qualify.protocol import check, pin


def name(packet):
    return "screen" if packet == 1 else f"part-{packet:05d}"


def parent(trial):
    start = trial.spec["start"]
    return dict(
        step=start,
        tokens=replay.TOKENS[start],
        world=m.WORLD,
        seed=42,
        recipe=trial.recipe.fixed(),
        config=asdict(trial.net.module.cfg),
        inventory=config.INVENTORY,
        long_dev=config.LONG_DEV,
        annotations=None,
        screen=trial.releases["screen"],
        data={name(p): trial.releases[name(p)] for p, *_ in train.bundles() if p <= start},
    )


def restore(trial, read, role, expected, digest):
    """Keep checked_restore's tensor and cursor checks. Replace only its I/O."""

    @torch.no_grad()
    def observed():
        actual = None

        def transport(kind, student, opt, required, sha):
            nonlocal actual
            actual, meta = read(kind, student, opt, required, sha)
            check(
                pin(actual)
                and actual == sha == digest
                and type(meta) is dict
                and m._same({k: meta.get(k) for k in expected}, expected)
                and expected.keys() <= meta.keys(),
                "wrong restore witness",
            )
            if role == "parent":
                check(
                    "blocked" not in meta
                    and pin(meta.get("source"))
                    and pin(meta.get("release_sha256")),
                    "unreviewed or blocked parent",
                )
            else:
                check(role == "snapshot" and m._same(meta, expected), "wrong private snapshot")
            return meta

        checked = bind(replay.checked_restore.__wrapped__, train=SimpleNamespace(restore=transport))
        meta = checked(role, trial.net.module, trial.opt, deepcopy(expected), digest)
        return actual, m.digest(meta)

    actual, witness = trial._boundary("restore-" + role, observed)
    # Observe the full restored groups and counters before adjusting the LR.
    trial.loaded(actual)
    return witness


def snapshot(trial, write):
    credit = trial.order.events[2]
    check(
        len(trial.order.events) == 3 and trial.order.next == "save" and credit["kind"] == "credit",
        "wrong snapshot boundary",
    )
    meta = dict(
        kind="state-disposable-v1",
        mode=trial.mode,
        plan=trial._tag[0],
        parent=trial.identity["checkpoint"],
        step=credit["step"],
        tokens=credit["tokens"],
        credit=m.digest(credit),
    )

    def observed():
        if trial.rank != 0:
            return None
        actual, readback = write(trial.net.module, trial.opt, deepcopy(meta))
        check(pin(actual) and m._same(readback, meta), "incomplete first-credit save")
        # A writer has access to the resident model and optimizer. Check that it
        # did not change the input to the upcoming disposable trace.
        state, sample = obs.fingerprints(trial.net.module, trial.opt, meta["step"], gradients=True)
        check(
            m._same(state, credit["state"]) and sample == credit["workers"][0]["sample"],
            "save changed resident state",
        )
        return actual

    pins = trial._boundary("write-snapshot", observed, same=False)
    check(
        len(pins) == m.WORLD and pin(pins[0]) and all(p is None for p in pins[1:]),
        "expected a single witnessed snapshot",
    )
    trial.saved(pins[0])
    return meta, pins[0]
