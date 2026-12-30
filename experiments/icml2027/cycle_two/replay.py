"""Keep DDP bucket placement fixed and audit each deliberate development restart.

PyTorch 2.8 DDP normally starts from one large bucket then rebuilds in gradient
arrival order. The first backward after a restart therefore uses a different
collective layout than a steady-state update. Request the 64 MiB layout from
the first backward and pay for unused-parameter traversal. This does not force
identical arithmetic across different devices, kernels or collective topologies.
"""

import math
from functools import wraps

from confirmation_training.binding import bind
from data import check, read, save
from training import train

PREVIOUS = {120: 0, 512: 120, 2048: 512}
POSITIONS = 32 * 16384


def fixed_ddp(model, **options):
    check(
        options.get("bucket_cap_mb") == 64
        and options.get("gradient_as_bucket_view") is True
        and options.get("broadcast_buffers") is False,
        "unexpected DDP policy",
    )
    return train.DDP(model, **options, find_unused_parameters=True, static_graph=False)


def boundary(out, recipe):
    """Do not silently compare a paused worker with a different restart schedule."""
    check(recipe.steps in PREVIOUS, "unregistered development horizon")
    first = PREVIOUS[recipe.steps]
    latest = out / "latest.json"
    if not first:
        check(not latest.exists(), "profile requires a fresh start")
        return None
    cursor = read(latest)
    check(
        cursor["step"] == first and cursor["file"] == f"step-{first:06d}.pt",
        "unexpected restart boundary",
    )
    return cursor


class Monitor:
    """Compare two disposable fresh-DDP updates to the two credited updates.

    At both boundaries the two rows of updates fit in one data bundle. Use
    the same rank partition, teacher, per-row seeds and token-dependent LR.
    Only the trainer advances its cursor, logs progress and publishes states.
    Its cumulative wall clock includes the discarded work and second restore.
    """

    def __init__(self, update, out, cursor):
        self.update = update
        self.out = out
        self.cursor = cursor
        self.start = cursor["step"] if cursor else 0
        self.expected = self.start + 1
        self.probes = {}
        self.results = []
        self.traced = False

    def __call__(self, net, opt, data, begin, n, b, step, device, recipe, extra=None, trace=None):
        check(
            step == self.expected and (n, b) == (16384, 32) and step <= recipe.steps,
            "unexpected training cursor",
        )
        check(
            not getattr(net, "_has_rebuilt_buckets", False),
            "DDP changed the reduction layout",
        )
        if trace is not None:
            check(step == 2 and not self.traced, "unexpected execution trace")
            self.traced = True
        else:
            check(step != 2 or self.traced, "missing execution trace")
            self.expected += 1
        lr = recipe.lr(step, step * POSITIONS)
        check(all(g["lr"] == lr for g in opt.param_groups), "wrong learning rate")

        if self.start and step == self.start + 1:
            check(begin + 2 * b <= len(data.rows), "restart crosses a bundle")
            for i in range(2):
                trial = step + i
                for group in opt.param_groups:
                    group["lr"] = recipe.lr(trial, trial * POSITIONS)
                metrics = self.update(
                    net, opt, data, begin + i * b, n, b, trial, device, recipe, extra, None
                )
                self.probes[trial] = metrics, train.sample(net, opt)
            # Same file and SHA already verified against the complete base by train.run.
            train.restore(
                self.out / self.cursor["file"],
                net.module,
                opt,
                {"step": self.start},
                self.cursor["sha256"],
            )
            for group in opt.param_groups:
                group["lr"] = lr

        metrics = self.update(net, opt, data, begin, n, b, step, device, recipe, extra, trace)
        check(
            all(
                math.isfinite(metrics[k])
                for k in (
                    "denoise",
                    "answers",
                    "router",
                    "state_loss",
                    "objective",
                    "grad",
                    "background",
                )
            ),
            "nonfinite training metric",
        )
        if step in self.probes:
            first, sample = self.probes.pop(step)
            stats = train.replay_check(first, metrics, sample, train.sample(net, opt))
            stats["exact"] = stats["max_abs"] == 0 and not any(stats["loss_differences"].values())
            checks = train.gather(stats)
            check(len(checks) == 8, "missing restart rank")
            self.results.append(dict(step=step, checks=checks))
            if not self.probes and train.dist.get_rank() == 0:
                save(
                    self.out / f"restart-{self.start}.json",
                    dict(
                        checkpoint=self.cursor,
                        world=8,
                        bucket_cap_mb=64,
                        discarded_positions=2 * POSITIONS,
                        credited_positions=2 * POSITIONS,
                        updates=self.results,
                    ),
                )
        return metrics


def bind_run(run):
    """Wrap an already source-bound training.train.run without changing module globals."""

    @wraps(run)
    def guarded(recipe, root, out, device, charge, teacher_path=None):
        monitor = Monitor(run.__globals__["update"], out, boundary(out, recipe))
        execute = bind(run, DDP=fixed_ddp, update=monitor)
        result = execute(recipe, root, out, device, charge, teacher_path)
        if result == "complete":
            check(
                monitor.expected == recipe.steps + 1 and not monitor.probes,
                "incomplete credited updates",
            )
        return result

    return guarded
