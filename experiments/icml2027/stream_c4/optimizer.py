"""Scope one vocabulary lease around a real streamed backward. No trainer mutation."""

from contextlib import ExitStack
from dataclasses import asdict, replace

import torch

from confirmation_training.binding import bind
from cycle_four import campaign, model, replay
from stream_update.adapter import CpuAutocast
from stream_update.state import fingerprint, state
from training import train

from . import CLASSES, MODES, previous, require, row_scope

START = 8954
END = START + 120
SIZE = 65536
BATCH = 16
POSITIONS = SIZE * BATCH


def indices(step):
    """Return the release start and global row offset for a disposable update."""
    require(type(step) is int and START < step <= END, "outside replay window")
    begin = replay.ROWS[step - 1]
    release = step - begin // BATCH
    stage, width, batch = train.STEPS[step - 1]
    require(
        (stage, width, batch) == (1, SIZE, BATCH)
        and release in (8835, 8963)
        and begin == (step - release) * BATCH
        and 0 <= begin <= 2048 - BATCH
        and replay.TOKENS[step] - replay.TOKENS[step - 1] == POSITIONS,
        "incompatible training cursor",
    )
    return release, begin


def active(net, recipe, mode):
    require(
        mode in MODES
        and type(recipe) is campaign.Recipe
        and recipe.arm in campaign.ROSTER
        and type(net) is (previous.Model if mode == "native" else CLASSES[mode])
        and net.cfg.hierarchy == recipe.arm.startswith("H")
        and net.cfg.rounds == int(recipe.arm[1])
        and (isinstance(net.refiner, model.ResidualReader) == (net.cfg.rounds == 2))
        and net.cfg.decoder == "ar"
        and net.cfg.alignment
        and net.cfg.retrieval == "lexical"
        and recipe.policy is not None
        and recipe.seed == 42
        and net.training
        and getattr(net, "_lease", None) is None,
        "incompatible reader or leaked lease",
    )


def binding(step, width, batch, device, begin, net, recipe, generated):
    if generated:
        require(
            device.type == "cpu"
            and train.dist.get_world_size() == 2
            and (width, batch, begin) == (320, 4, 0)
            and step in (1, 2)
            and net.cfg == replace(model.preset(recipe.arm, "tiny"), ce_chunk=13),
            "synthetic fixture only",
        )
    else:
        require(
            device.type == "cuda"
            and train.dist.get_world_size() == 8
            and device.index == train.dist.get_rank()
            and recipe.arm == "F2"
            and (width, batch) == (SIZE, BATCH)
            and indices(step)[1] == begin
            and net.cfg == model.preset(recipe.arm, "200m")
            and net.cfg.ce_chunk == 256
            and recipe.stream.get(str(SIZE), [4096, 16]) == [4096, 16],
            "wrong production update",
        )


class ScopedUpdate:
    def __init__(self, mode, *, generated=False, proof=True):
        require(
            mode in MODES
            and type(proof) is bool
            and type(generated) is bool
            and (proof or not generated),
            "invalid mode",
        )
        self.mode = mode
        self.generated = generated
        self.proof = proof
        self.native = bind(train.update, backward=self.backward)
        self.pre_clip = None
        self.visited = []
        self.leases = []

    def backward(
        self,
        net,
        bundle,
        begin,
        portion,
        step,
        batch,
        device,
        recipe,
        packed,
        extra=None,
        trace=None,
    ):
        require(not packed and trace is None, "packed or traced comparison")
        rank = train.dist.get_rank()
        world = train.dist.get_world_size()
        self.visited = []
        self.leases = []
        self.pre_clip = None
        with ExitStack() as scopes:

            def inputs(data, start, members, cursor, where, cfg):
                scopes.close()
                require(
                    members == [rank + world * len(self.visited)]
                    and data is bundle
                    and start == begin
                    and cursor == step
                    and where == device
                    and cfg is recipe,
                    "unmatched row schedule",
                )
                rows, linked, seeds = train.inputs(
                    data, start, members, cursor, where, cfg
                )
                require(
                    seeds == [42 + 64 * step + members[0]], "changed corruption seed"
                )
                self.visited.append(members[0])
                lease = scopes.enter_context(row_scope(net.module))
                if lease is not None:
                    self.leases.append(lease)
                return rows, linked, seeds

            dependencies = {"inputs": inputs}
            if self.generated:
                dependencies["torch"] = CpuAutocast()
            patched = bind(train.backward, **dependencies)
            value = patched(
                net,
                bundle,
                begin,
                portion,
                step,
                batch,
                device,
                recipe,
                packed,
                extra,
                trace,
            )
        active(net.module, recipe, self.mode)
        require(
            self.visited == [rank, rank + world]
            and len(self.leases) == (2 if self.mode in ("cast", "both") else 0)
            and all(
                v.backward == v.casts == 1 and v.replay > 0 and v.forward > 0
                for v in self.leases
            ),
            "incomplete or overlapping row scopes",
        )
        if self.proof:
            self.pre_clip = gradient_digest(net.module)
        return value

    def apply(self, net, opt, data, begin, width, batch, step, device, recipe, extra):
        active(net.module, recipe, self.mode)
        binding(step, width, batch, device, begin, net.module, recipe, self.generated)
        require(
            type(extra) is train.Targets and extra.teacher is None and not extra.labels,
            "unexpected teacher or supervision",
        )
        token = replay.TOKENS[step]
        lr = recipe.lr(step, token)
        for group in opt.param_groups:
            group["lr"] = lr
        stats = self.native(
            net, opt, data, begin, width, batch, step, device, recipe, extra
        )
        require(stats["packed"] is None and stats["lr"] == lr, "wrong policy or rate")
        result = dict(
            step=step, rows=self.visited.copy(), leases=[asdict(c) for c in self.leases]
        )
        if self.proof:
            result.update(
                pre_clip=self.pre_clip,
                post=state(net.module, opt, step, True),
                loss=loss_record(stats),
            )
        else:
            require(self.pre_clip is None, "timed proof work")
            result.update(measurement=stats)
        return result


def gradient_digest(model):
    params = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    require(
        all(
            isinstance(g, torch.Tensor) and g.dtype == torch.float32
            for g in params.values()
        ),
        "incomplete synchronized gradients",
    )
    return fingerprint(params)


def loss_record(stats):
    """Exact training observables, excluding time and device counters."""
    keys = (
        "denoise",
        "answers",
        "router",
        "state_loss",
        "background",
        "objective",
        "answer_count",
        "grad",
        "width",
        "batch",
        "packed",
        "lr",
    )
    return {k: stats[k] for k in keys}
