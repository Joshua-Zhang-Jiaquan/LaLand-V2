"""Synthetic receipt, payload and command checks. No production archives."""

from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data import bundle_path, bundles, read, save, sha
from evaluation.long_context import digest
from state_loop import model, recipe
from state_score import load
from state_score.__main__ import main
from state_score.checkpoint import _receipt
from training import config


def synthetic(step, arm, root, releases, release):
    registered = recipe.Recipe(**recipe.design(arm))
    diffs = dict.fromkeys(("denoise", "answers", "router", "state_loss", "objective", "grad"), 0.0)
    replay = {
        str(k): dict(
            step=start + 1,
            execution_sha256="3" * 64,
            checks=[dict(max_abs=0.0, values=100, loss_differences=diffs) for _ in range(8)],
        )
        for k, start in enumerate(config.STARTS)
        if start < step
    }
    keys = [bundle_path(root, start).name for start, *_ in bundles() if start <= step]
    return dict(
        step=step,
        seed=42,
        world=8,
        hours=8.0,
        recipe=registered.fixed(),
        data={k: releases[k] for k in keys},
        screen=releases["screen"],
        config=asdict(recipe.preset(arm)),
        annotations=None,
        inventory=config.INVENTORY,
        long_dev=config.LONG_DEV,
        source=recipe.identity("research"),
        release_sha256=release,
        tokens=sum(b * n for _, n, b in config.STEPS[:step]),
        pins=registered.pin_steps,
        best={"0": [4.0, 120]},
        cost_steps={},
        replays=replay,
    )


class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "step-000128.pt"
        self.release = "9" * 64
        self.releases = {bundle_path(self.root, i).name: digest(i) for i, *_ in bundles()}
        for scope in (
            patch.object(config, "releases", return_value=self.releases),
            patch.object(recipe, "make", side_effect=lambda arm: model.make(arm, "tiny")),
            patch.object(recipe, "preset", side_effect=lambda arm: model.preset(arm, "tiny")),
        ):
            scope.start()
            self.addCleanup(scope.stop)
        m = model.make("D2", "tiny")
        self.meta = synthetic(128, "D2", self.root, self.releases, self.release)
        active = [p for p in m.parameters() if p.requires_grad]
        split = sum(p.ndim < 2 for p in active)
        ids = list(range(len(active)))
        self.raw = dict(
            model=m.state_dict(),
            meta=self.meta,
            optimizer=dict(
                param_groups=[dict(params=ids[:split]), dict(params=ids[split:])],
                state={
                    i: dict(
                        step=torch.tensor(128.0),
                        exp_avg=torch.zeros_like(p),
                        exp_avg_sq=torch.zeros_like(p),
                    )
                    for i, p in enumerate(sorted(active, key=lambda p: p.ndim >= 2))
                },
            ),
        )

    def write(self):
        torch.save(self.raw, self.path)
        pin = sha(self.path)
        save(self.path.with_suffix(".json"), dict(self.meta, sha256=pin))
        return dict(arm="D2", step=128, sha256=pin, release_sha256=self.release)

    def test_ordinary_and_tail_cursors(self):
        model, identity = load(self.path, self.root, **self.write())
        self.assertFalse(model.training)
        self.assertEqual(identity["positions"], 128 * 524288)
        for key, x in model.state_dict().items():
            self.assertTrue(torch.equal(x, self.raw["model"][key]))
        for arm, step in zip(("D2", "D1", "P2", "P1"), (120, 8834, 8954, 11778), strict=True):
            meta = synthetic(step, arm, self.root, self.releases, self.release)
            rec = _receipt(self.root, meta, arm, step, self.release)
            self.assertEqual(rec.steps, 11778)
            self.assertEqual(rec.arm, arm)
            if step == 8834:
                self.assertEqual(meta["tokens"], 8833 * 16384 * 32 + 15936 * 16)
            if step == 11778:
                self.assertEqual(meta["tokens"], 10**10)

    def test_signed_but_inconsistent_receipts(self):
        params = self.write()
        for change in (
            dict(sha256="8" * 64),
            dict(arm="P2"),
            dict(step=120),
            dict(release_sha256="a" * 64),
        ):
            with self.assertRaises(ValueError):
                load(self.path, self.root, **{**params, **change})
        for change in (
            dict(step=129),
            dict(tokens=self.meta["tokens"] - 1),
            dict(seed=42.0),
            dict(world=4),
            dict(blocked=128),
            dict(source="0" * 64),
            dict(recipe=dict(self.meta["recipe"], teacher_sha256="a" * 64)),
            dict(config=dict(self.meta["config"], rounds=1)),
            dict(data={}),
            dict(replays={}),
            dict(pins=[128]),
        ):
            with patch.dict(self.meta, change), self.assertRaises(ValueError):
                load(self.path, self.root, **self.write())
        params = self.write()
        side = self.path.with_suffix(".json")
        save(side, dict(read(side), hours=9.0))
        with self.assertRaisesRegex(ValueError, "differs from payload"):
            load(self.path, self.root, **params)

    def test_optimizer_and_weights(self):
        state = self.raw["optimizer"]["state"]
        with (
            patch.dict(state[0], step=torch.tensor(127.0)),
            self.assertRaisesRegex(ValueError, "Adam cursor"),
        ):
            load(self.path, self.root, **self.write())
        with (
            patch.dict(state[0], exp_avg=torch.zeros(0)),
            self.assertRaisesRegex(ValueError, "Adam state"),
        ):
            load(self.path, self.root, **self.write())
        key, tensor = next(iter(self.raw["model"].items()))
        for bad in (tensor.half(), tensor.flatten()[:0], tensor * float("nan")):
            with (
                patch.dict(self.raw["model"], {key: bad}),
                self.assertRaisesRegex(ValueError, "weights"),
            ):
                load(self.path, self.root, **self.write())

    def test_cli_generated_aggregate_only(self):
        args = [
            "state_score",
            "--data",
            str(self.root),
            "--checkpoint",
            str(self.path),
            "--step",
            "128",
            "--arm",
            "D2",
            "--release-sha256",
            self.release,
            "--sha256",
            self.write()["sha256"],
        ]
        out = StringIO()
        with (
            patch("sys.argv", args),
            redirect_stdout(out),
            patch("state_score._documents", return_value=np.zeros((232, 16384), dtype="<u4")),
            patch("state_score.paired", return_value=torch.ones((2, 2, 3, 2, 1, 256))),
        ):
            main()
        result = json.loads(out.getvalue())
        self.assertEqual(result["scores"]["documents"], 232)
        self.assertNotIn(str(self.root), out.getvalue())
        self.assertEqual(result["scores"]["nats_per_token"]["native.live.context"]["mean"], 0)
