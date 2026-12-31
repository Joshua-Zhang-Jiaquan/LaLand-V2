"""Cycle four uses the full 10B optimizer schedule and fixed DDP bucket layout."""

import math
from functools import wraps
from itertools import accumulate

import torch

from confirmation_training.binding import bind
from cycle_two.replay import fixed_ddp
from data import check, read, save, sha
from evaluation.long_context import is_hash
from training import train

from .campaign import PINS, POSITIONS, STOPS

TOKENS = (0, *accumulate(POSITIONS))
# A bundle may contain fewer than 128 updates at long widths and the 16K tail.
ROWS = tuple(row * b for _, _, b, count in train.bundles() for row in range(count))


def last_milestone(step):
    check(type(step) is int and STOPS[0] <= step <= STOPS[-1], "invalid checkpoint step")
    return max(i for i in PINS if i <= step)


def boundary(out, recipe):
    """Accept a reviewed pause anywhere after the full hardware profile."""
    stop = recipe.steps
    check(
        type(stop) is int and stop in STOPS,
        "outside registered training schedule",
    )
    latest = out / "latest.json"
    if stop == STOPS[0]:
        check(not latest.exists() and not (out / "training.jsonl").exists(), "dirty profile output")
        return None
    cursor = read(latest)
    step = cursor["step"]
    last_milestone(step)
    check(
        step < stop
        and not any(step < i < stop for i in STOPS)
        and cursor["file"] == f"step-{step:06d}.pt"
        and is_hash(cursor["sha256"]),
        "invalid development restart",
    )
    return cursor


@torch.no_grad()
def checked_restore(path, model, opt, expected, digest):
    """Check all counters and optimizer tensors at the restore, before any new updates."""
    state = train.restore(path, model, opt, expected, digest)
    active = [p for p in model.parameters() if p.requires_grad]
    check(active and set(opt.state) == set(active), "missing or foreign Adam state")
    valid = []
    for p in active:
        entry = opt.state[p]
        counter = entry["step"]
        check(counter.numel() == 1, "invalid Adam counter")
        valid.append(counter.reshape(()).to(device=p.device) == state["step"])
        valid.append(torch.isfinite(p).all())
        for key in ("exp_avg", "exp_avg_sq"):
            moment = entry[key]
            check(moment.shape == p.shape and moment.dtype == p.dtype, "invalid Adam moment")
            valid.append(torch.isfinite(moment).all())
        valid.append((entry["exp_avg_sq"] >= 0).all())
    check(torch.stack(valid).all().item(), "invalid restored weights, moments or step")
    return state


def next_bundle(root, step, width, batch):
    """The next disposable update can start a new release or the short 16K tail."""
    start, n, b, count = next(x for x in train.bundles() if x[0] == step)
    check((n, b) == (width, batch), "restart changes the training shape")
    path = train.bundle_path(root, start)
    check(sha(path / "release.json") == train.releases(root)[path.name], "changed next release")
    bundle = train.Bundle(path)
    check(bundle.x.shape == (count * b, n), "wrong next bundle shape")
    return bundle


class Restart:
    """Replay on each clean restart including a pause away from a named milestone.

    Validate credited updates and each original second-update execution trace.
    Extra probes have no cursor or log credit. The trainer clock includes
    their time, data loading, teacher execution and restores.
    """

    def __init__(self, update, root, out, cursor):
        self.root, self.out, self.cursor = root, out, cursor
        self.start = cursor["step"] if cursor else 0
        self.update = update
        self.expected = self.start + 1
        self.traced = set()
        self.discarded = 0
        self.pending = {}
        self.results = []

    def _probe(self, net, opt, data, step, device, recipe, extra):
        def reset():
            checked_restore(
                self.out / self.cursor["file"],
                net.module,
                opt,
                {"step": self.start},
                self.cursor["sha256"],
            )

        # With only one update left, compare two independent repetitions of it
        # with the one credited update. Never read beyond the requested horizon.
        for trial in (step, min(step + 1, recipe.steps)):
            if trial in self.pending:
                reset()
            _, n, b = train.STEPS[trial - 1]
            row = ROWS[trial - 1]
            bundle = next_bundle(self.root, trial, n, b) if trial != step and row == 0 else data
            check(row + b <= len(bundle.rows), "incomplete probe")
            for group in opt.param_groups:
                group["lr"] = recipe.lr(trial, TOKENS[trial])
            metrics = self.update(net, opt, bundle, row, n, b, trial, device, recipe, extra, None)
            self.discarded += n * b
            self.pending.setdefault(trial, []).append((metrics, train.sample(net, opt)))
        reset()
        for group in opt.param_groups:
            group["lr"] = recipe.lr(step, TOKENS[step])

    def __call__(self, net, opt, data, begin, n, b, step, device, recipe, extra=None, trace=None):
        check(
            step == self.expected
            and step <= recipe.steps
            and (n, b) == train.STEPS[step - 1][1:]
            and begin == ROWS[step - 1],
            "unexpected training cursor",
        )
        check(not getattr(net, "_has_rebuilt_buckets", False), "DDP changed the reduction layout")
        second = step == train.STARTS[train.STEPS[step - 1][0]] + 1
        if trace is not None:
            check(second and step not in self.traced, "unexpected execution trace")
            self.traced.add(step)
        else:
            check(not second or step in self.traced, "missing execution trace")
            self.expected += 1
        lr = recipe.lr(step, TOKENS[step])
        check(all(g["lr"] == lr for g in opt.param_groups), "wrong learning rate")
        if self.start and step == self.start + 1 and not self.discarded:
            self._probe(net, opt, data, step, device, recipe, extra)
        metrics = self.update(net, opt, data, begin, n, b, step, device, recipe, extra, trace)
        check(
            all(
                math.isfinite(metrics[k])
                for k in (
                    "objective",
                    "denoise",
                    "answers",
                    "router",
                    "state_loss",
                    "grad",
                    "background",
                )
            ),
            "nonfinite training metric",
        )
        # On the second update of each stage, train.run restores the previous
        # checkpoint after tracing and credits only the untraced repetition.
        if trace is not None:
            return metrics
        if step in self.pending:
            actual = train.sample(net, opt)
            for first, sample in self.pending.pop(step):
                stats = train.replay_check(first, metrics, sample, actual)
                stats["exact"] = stats["max_abs"] == 0 and not any(
                    stats["loss_differences"].values()
                )
                checks = train.gather(stats)
                check(len(checks) == 8, "missing restart rank")
                self.results.append(dict(step=step, checks=checks))
            if train.dist.get_rank() == 0:
                save(
                    self.out / f"restart-{self.start}.json",
                    dict(
                        checkpoint=self.cursor,
                        world=8,
                        bucket_cap_mb=64,
                        discarded_positions=self.discarded,
                        credited_positions=TOKENS[step] - TOKENS[self.start],
                        updates=self.results,
                    ),
                )
        return metrics


def bind_run(run):
    @wraps(run)
    def guarded(recipe, root, out, device, charge, teacher_path=None):
        monitor = Restart(run.__globals__["update"], root, out, boundary(out, recipe))
        execute = bind(run, DDP=fixed_ddp, update=monitor, restore=checked_restore)
        result = execute(recipe, root, out, device, charge, teacher_path)
        if result == "complete":
            check(
                monitor.expected == recipe.steps + 1 and not monitor.pending,
                "incomplete credited updates",
            )
        return result

    return guarded
