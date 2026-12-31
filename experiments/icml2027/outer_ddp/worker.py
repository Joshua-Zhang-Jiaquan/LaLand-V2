"""One local CPU rank. The launcher manages the rendezvous and resource limits."""

from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import timedelta
import io
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import distributed as dist

import stream_c4
from confirmation_training.binding import bind
from cycle_four import campaign, model, replay
from cycle_two.replay import fixed_ddp
from stream_c4.optimizer import gradient_digest, loss_record
from stream_outer import model as outer
from stream_outer.audit import _entries
from stream_update.adapter import CpuAutocast
from stream_update.state import fingerprint, state
from training import train
from window_gain import digest

from . import TREATMENTS, WIDTHS, compare, require, source_digest, visits


class Generated:
    def __init__(self, step):
        width = WIDTHS[step - 1]
        self.rows = [{"answers": []} for _ in range(4)]
        self.linked = 3 if step == 1 else 0
        spans = [(96, 100), (128, 132), (width - 32, width - 29)]
        self.rows[self.linked]["answers"] = spans
        generator = torch.Generator().manual_seed(42 + step)
        self.ids = torch.randint(96, (4, width), generator=generator)
        self.ids[:, 124:132] = self.ids[:, 16:24]
        self.mask = torch.zeros_like(self.ids)
        for a, b in spans:
            self.mask[self.linked, a:b] = 1

    def get(self, index):
        return self.ids[index].numpy(), self.mask[index].numpy()


def build(mode, treatment, saved=None):
    torch.default_generator.manual_seed(42)
    if treatment == "original":
        net = stream_c4.make("F2", mode, ce_chunk=13)
    else:
        net = outer.make("F2", mode, ce_chunk=13, bypass=treatment == "bypass")
    require(net.cfg == replace(model.preset("F2", "tiny"), ce_chunk=13)
            and type(net.refiner) is model.ResidualReader, "expected residual F2")
    opt = train.optimizer(net.train(), False)
    if saved is not None:
        weights, groups = torch.load(saved, map_location="cpu", weights_only=True)
        net.load_state_dict(weights, strict=True)
        opt.load_state_dict(groups)
    return fixed_ddp(
        net, broadcast_buffers=False, gradient_as_bucket_view=True, bucket_cap_mb=64,
    ), opt


def update(ddp, opt, step, recipe, treatment):
    """Use the trainer's actual accumulation, collective, clipping and optimizer path."""
    width = WIDTHS[step - 1]
    data = Generated(step)
    device = torch.device("cpu")
    rank = dist.get_rank()
    net = ddp.module
    # Override tiny geometry only. The frozen recipe rejects non-production widths.
    config = SimpleNamespace(**dict(vars(recipe), stream={str(width): [64, 2]}))
    for group in opt.param_groups:
        group["lr"] = recipe.lr(step, replay.TOKENS[step])
    traces, outputs, chunks = [], [], []
    values = {}
    scopes = ExitStack()

    def inputs(bundle, start, members, cursor, where, cfg):
        scopes.close()
        require(net._lease is None and getattr(net, "_trace", None) is None,
                "row scope leaked")
        index = rank + 2 * len(traces)
        require(bundle is data and start == 0 and members == [index] and cursor == step
                and where == device and cfg is config, "changed row placement")
        if traces:
            values["local_grad"] = gradient_digest(net)
        rows, linked, seeds = train.inputs(bundle, start, members, cursor, where, cfg)
        sparse = index == data.linked
        require(seeds == [42 + 64 * step + index] and linked.tolist() == [sparse]
                and rows[-1].sum().item() == (11 if sparse else width),
                "wrong corruption or label count")
        trace = scopes.enter_context(_entries(net))
        lease = scopes.enter_context(stream_c4.row_scope(net))
        traces.append((trace, lease))
        return rows, linked, seeds

    def combine(out, linked, batch, cfg, world):
        require(len(outputs) in (0, 1) and ddp.require_backward_grad_sync == bool(outputs)
                and world == 2 and batch == train.Batch(width, 4, 3, 11),
                "wrong DDP accumulation or denominators")
        loss, chunk = train.combine(out, linked, batch, cfg, world)
        ce = out[0].detach().sum()
        scale = 0.05 / 11 if linked.item() else 0.95 / (3 * width)
        require(torch.equal(loss.detach(), ce * ce.new_tensor(scale) * 2),
                "wrong normalized row loss")
        outputs.append(fingerprint({str(i): x for i, x in enumerate((*out, loss, chunk))}))
        chunks.append(chunk)
        return loss, chunk

    def backward(*args, **kw):
        native = bind(train.backward, torch=CpuAutocast(), inputs=inputs, combine=combine)
        with scopes:
            totals = native(*args, **kw)
        require(len(traces) == len(outputs) == 2 and net._lease is None
                and getattr(net, "_trace", None) is None, "incomplete accumulated update")
        # Independently verify the global sum in rank order at FP32 precision.
        parts = train.gather((chunks[0] + chunks[1]).tolist())
        expected = torch.tensor(parts, dtype=torch.float32).sum(0)
        require(torch.equal(totals, expected), "global reduction mismatch")
        values["totals"] = totals.tolist()
        values["pre_clip"] = gradient_digest(net)
        return totals

    result = bind(train.update, backward=backward)(
        ddp, opt, data, 0, width, 4, step, device, config, train.Targets(net.cfg, None, None)
    )
    plain, linked = values["totals"][:2]
    require(result["packed"] is None and result["answer_count"] == 11
            and result["denoise"] == plain / (3 * width) and result["answers"] == linked / 11
            and math.isclose(result["objective"], 0.95 * plain / (3 * width) + 0.05 * linked / 11,
                             rel_tol=1e-14), "wrong global objective")
    local = train.gather(dict(grad=values.pop("local_grad"), rows=outputs))
    require(local[0]["grad"] != local[1]["grad"], "first backward already synchronized")
    values.update(local=digest(local), post=state(net, opt, step, True), loss=loss_record(result))
    train.consensus(values)
    observed = []
    for trace, lease in traces:
        require(lease.casts == lease.backward == 1 and min(lease.forward, lease.replay) > 0,
                "wrong vocabulary lease")
        observed.append(dict(lease=asdict(lease), visits=visits(width, trace, treatment)))
    return dict(values=values, rows=[row for group in train.gather(observed) for row in group])


def exercise(mode, treatment, recipe):
    ddp, opt = build(mode, treatment)
    initial = train.consensus(state(ddp.module, opt, 0, False))
    first = update(ddp, opt, 1, recipe, treatment)
    saved = io.BytesIO()
    torch.save((ddp.module.state_dict(), opt.state_dict()), saved)
    second = update(ddp, opt, 2, recipe, treatment)
    del ddp, opt
    saved.seek(0)
    ddp, opt = build(mode, treatment, saved)
    require(state(ddp.module, opt, 1, False) == dict(first["values"]["post"], gradients=None),
            "serialized restore changed training state")
    repeated = update(ddp, opt, 2, recipe, treatment)
    require(repeated == second, "restored update or trace differs")
    return initial, [first, second]


def rehearse():
    recipe = campaign.Recipe(**campaign.design("F2"))
    require(recipe.answer_norm and recipe.answer_weight == 0.05
            and recipe.router_weight == recipe.state_weight == 0, "unexpected objective")
    result = dict(source_sha256=source_digest(), reader="F2", widths=WIDTHS, torch=str(torch.__version__),
                  backend=dist.get_backend(), ranks=dist.get_world_size(), modes={})
    for mode in ("cast", "both"):
        counts = {}
        for treatment in TREATMENTS:
            start, pair = exercise(mode, treatment, recipe)
            if treatment == "original":
                baseline = pair
                initial = start
            require(initial == start, "different initialization")
            counts[treatment] = compare(baseline, pair, treatment)
        checks = []
        for row in baseline:
            v = row["values"]
            checks.append(dict(
                step=v["post"]["step"], normalized_objective=v["loss"]["objective"],
                norm=v["loss"]["grad"], gradients_changed=v["pre_clip"] != v["post"]["gradients"],
                pre_clip=v["pre_clip"], local=v["local"], post=v["post"], full=digest(v),
            ))
        result["modes"][mode] = dict(initial=digest(initial), updates=checks,
                                     matched_restarts=len(TREATMENTS), counts=counts)
    return result


def main():
    directory = Path(sys.argv[1]).resolve()
    rank = int(sys.argv[2])
    require(directory.parent == Path(__file__).resolve().parent and rank in (0, 1)
            and os.environ["GLOO_SOCKET_IFNAME"] == "lo" and os.environ["CUDA_VISIBLE_DEVICES"] == "",
            "use the local rehearsal launcher")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group("gloo", init_method=(directory / "store").as_uri(), world_size=2,
                            rank=rank, timeout=timedelta(seconds=120))
    try:
        result = train.consensus(rehearse())
        if not rank:
            (directory / "result.json").write_text(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
