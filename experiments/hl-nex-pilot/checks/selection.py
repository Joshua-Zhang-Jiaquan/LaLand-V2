import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import tune

from laland.hl_objective import chunk_ce
from laland.hl_train import compatible_fork, configuration, options

torch.manual_seed(42)
x = torch.randn(3, 3011, 32, requires_grad=True)
w = torch.randn(311, 32, requires_grad=True)
ids = torch.randint(311, (3, 3011))
valid = torch.rand((3, 3011)) > 0.05
stats = []
for chunk in (64, 512, 1024, 4096, 8192):
    losses = chunk_ce(x, w, ids, valid, chunk)
    stats.append((losses, *torch.autograd.grad(losses.sum(), (x, w))))
for stat in stats[1:]:
    for a, b in zip(stats[0], stat):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-5)
print("Masked CE loss, hidden and weight gradients agree")
# Standalone fixture. No local corpus or run metadata required.
base = dict(
    layout=dict(world=8, local=8, sharded=False, micro=4, accumulation=4),
    config=dict(size="pilot", windows=128, context=4096),
    variant="low",
    world=8,
    data="fixture",
    target="cpu",
    foundation=None,
    source="mock",
    seed=42,
    horizon=3815,
)
data = [
    dict(
        step=i,
        attempt="mock",
        positions=524288,
        padding=0,
        ce=5.1,
        active_targets=524000,
        peak_reserved=22 * tune.GIB,
        gate=0.01,
        lr_L=0.0002,
        lr_H=0.0003,
        sources={"en": 524288},
        validation=dict.fromkeys(("english", "chinese", "math", "qa"), 5.0),
    )
    for i in range(1, 13)
]
for mode in ("normal", "reject", "fallback", "control_oom", "tie"):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def fake(cmd, **kw):
            name = Path(kw["stdout"].name).name.split("-")[0]
            action = cmd[2]
            a = options(argparse.ArgumentParser()).parse_args(cmd[3:])
            c = configuration(a)
            branch = 954 if a.foundation else 0
            a.out.mkdir(exist_ok=True)
            if action == "screen":
                run = dict(
                    base,
                    phase=action,
                    config=c,
                    layout=dict(base["layout"], micro=a.micro, accumulation=16 // a.micro),
                    variant=a.variant,
                    branch=branch,
                )
                if branch:
                    assert compatible_fork(base, run)
                    assert not compatible_fork(base, dict(run, layout=dict(run["layout"], local=4)))
                tune.publish(a.out / "run.json", run)
                with (a.out / "train.jsonl").open("w") as f:
                    for r in data:
                        item = dict(
                            r,
                            cached_ce_rows=35000 if tune.CE_LIVE[name] else 0,
                            peak_allocated=14 * tune.GIB,
                            step=r["step"] + branch,
                            seconds=dict(I=14, J=12, K=13, G=19, H=20, A=30)[name],
                            peak_board_estimate=dict(I=62, J=68, K=72.7, G=54, H=60, A=32)[name]
                            * tune.GIB,
                            grad=dict(L=1, H=1, interface=1),
                            validation=data[0]["validation"],
                        )
                        if mode == "reject" and name in ("I", "J"):
                            item["peak_board_estimate"] = 73.1 * tune.GIB
                        if mode == "control_oom" and name in ("H", "G"):
                            item["peak_board_estimate"] = 74 * tune.GIB
                        if mode == "tie" and name == "K":
                            item["seconds"] = 12.2
                        if mode == "reject" and name == "K":
                            item["ce"] += 0.2
                        print(json.dumps(item), file=f)
            if action == "profile":
                if mode == "fallback" and name == "J":
                    return SimpleNamespace(returncode=1)
                tune.publish(a.out / "receipt.json", dict(measured=100))
            if action == "train":
                path = a.out / f"step-{a.steps:08d}"
                path.mkdir()
                (path / "complete.json").touch()
            return SimpleNamespace(returncode=0)

        with patch("subprocess.run", fake):
            for args in [("low", 0, 954), ("iterative", 954, 3815)]:
                tune.stage(root, "store", *args)
                res = tune.read(root / f"sweep-{args[0]}" / "winner.json")
                assert (
                    res["name"]
                    == dict(normal="J", reject="G", fallback="K", control_oom="J", tie="K")[mode]
                )
        print("passed simulation", mode)
