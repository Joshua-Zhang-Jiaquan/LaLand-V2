"""Explicit rank-local gradient sums and clipped multi-step optimizer comparisons."""

import io

import torch
from torch import distributed as dist

import stream_c4
from confirmation_training.binding import bind
from cycle_four import campaign, replay
from outer_ddp import worker as base
from stream_c4.optimizer import gradient_digest
from stream_update.state import fingerprint, state
from training import train
from window_gain import digest

from . import PATHS, WIDTHS, require, source_digest, verify


class Concentrated(base.Generated):
    def __init__(self, step):
        super().__init__(1 if step in (1, 3) else 2)
        self.ids.view(4, -1, 8)[:, :, 1:] = 42 + step


def euclidean(named):
    norms = [torch.linalg.vector_norm(value) for value in named.values()]
    return torch.linalg.vector_norm(torch.stack(norms))


def explicit_step(net, opt, recipe, step):
    """Accumulate independently on each rank and gather vectors without a DDP reducer."""
    data = Concentrated(step)
    width = WIDTHS[step - 1]
    rank = dist.get_rank()
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = recipe.lr(step, replay.TOKENS[step])
    outputs = []
    for index in (rank, rank + 2):
        rows, linked, seeds = train.inputs(data, 0, [index], step, torch.device("cpu"), recipe)
        scale = 0.05 / 11 if linked.item() else 0.95 / (3 * width)
        with stream_c4.row_scope(net):
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                out = net(*rows, segment=64, group=2, seeds=seeds)
                ce = out[0].sum()
                loss = ce * ce.new_tensor(scale) * 2
                # Only for the prior harness's joint fingerprint of outputs and first gradients.
                _, chunk = train.combine(out, linked, train.Batch(width, 4, 3, 11), recipe, 2)
                outputs.append(fingerprint({str(i): x for i, x in enumerate((*out, loss, chunk))}))
            loss.backward()
        if index == rank:
            first = gradient_digest(net)
    records = train.gather(dict(grad=first, rows=outputs))

    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
    local = torch.cat([p.grad.flatten() for p in params.values()])
    gathered = [torch.empty_like(local) for _ in range(2)]
    dist.all_gather(gathered, local)
    summed = gathered[0] + gathered[1]
    parts = (summed * 0.5).split([p.numel() for p in params.values()])
    mean = {k: part.view_as(params[k]) for k, part in zip(params, parts, strict=True)}
    norm = euclidean(mean)
    require(norm.item() > 1.0, f"inactive clipping at step {step}, norm {norm.item()}")
    coefficient = 1.0 / (norm + 1e-6)
    clipped = {name: grad * coefficient for name, grad in mean.items()}
    for name, p in params.items():
        p.grad = clipped[name]
    before = fingerprint(net.state_dict())
    opt.step()
    after = state(net, opt, step, True)
    require(before != after["model"], "no parameter update")
    return train.consensus(dict(
        step=step, first_local=[r["grad"] for r in records], local=digest(records),
        sum=fingerprint({"sum": summed}),
        pre_clip=fingerprint(mean), norm=norm.item(), coefficient=coefficient.item(),
        clipped_norm=euclidean(clipped).item(), post=after,
    ))


def reference(recipe):
    torch.default_generator.manual_seed(42)
    net = stream_c4.make("F2", "cast", ce_chunk=13).train()
    opt = train.optimizer(net, False)
    start = train.consensus(state(net, opt, 0, False))
    checks = [explicit_step(net, opt, recipe, i) for i in range(1, len(WIDTHS) + 1)]
    verify(checks)
    return start, checks


def matched_update(ddp, opt, recipe, treatment, check):
    """Retain the original trainer's forward, DDP, clipping and AdamW implementation."""
    apply = bind(base.update, Generated=Concentrated, WIDTHS=WIDTHS)
    result = apply(ddp, opt, check["step"], recipe, treatment)
    values = result["values"]
    require(values["local"] == check["local"] and values["pre_clip"] == check["pre_clip"],
            "independent first or averaged gradients disagree")
    require(values["loss"]["grad"] == check["norm"]
            and values["post"] == check["post"], "clipping or optimizer discrepancy")
    return result


def continuation(mode, treatment, recipe, initial, checks):
    ddp, opt = base.build(mode, treatment)
    require(state(ddp.module, opt, 0, False) == initial, "different initialization")
    first = matched_update(ddp, opt, recipe, treatment, checks[0])
    saved = io.BytesIO()
    torch.save((ddp.module.state_dict(), opt.state_dict()), saved)
    tail = [matched_update(ddp, opt, recipe, treatment, item) for item in checks[1:]]
    del ddp, opt
    saved.seek(0)
    ddp, opt = base.build(mode, treatment, saved)
    require(state(ddp.module, opt, 1, False) == dict(checks[0]["post"], gradients=None),
            "incorrect serialized restart")
    for expected, check in zip(tail, checks[1:], strict=True):
        require(matched_update(ddp, opt, recipe, treatment, check) == expected,
                "resume changed an update or execution trace")
    return [first, *tail]


def rehearse():
    recipe = campaign.Recipe(**campaign.design("F2"))
    require(recipe.answer_norm and recipe.answer_weight == 0.05
            and recipe.router_weight == recipe.state_weight == 0, "unexpected objective")
    initial, checks = reference(recipe)
    compare = bind(base.compare, WIDTHS=WIDTHS)
    modes = {}
    for mode, treatment in PATHS:
        current = continuation(mode, treatment, recipe, initial, checks)
        if treatment == "original":
            original = current
        counts = compare(original, current, treatment)
        signature = digest([row["values"] for row in current])
        if not modes:
            baseline = signature
        require(signature == baseline, "different training numerics across paths")
        modes[f"{mode}_{treatment}"] = dict(
            replayed_steps=[2, 3], three_updates=signature, counts=counts,
        )
    return dict(reader="F2", torch=str(torch.__version__), backend=dist.get_backend(),
                ranks=dist.get_world_size(), widths=WIDTHS, source_sha256=source_digest(),
                initial=digest(initial), updates=checks, paths=modes)


if __name__ == "__main__":
    bind(base.main, __file__=__file__, rehearse=rehearse)()
