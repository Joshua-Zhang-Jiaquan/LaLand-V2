"""Hold segment and group boundaries fixed. Measure the tiled vocabulary product directly."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from types import SimpleNamespace

import torch
from architecture import build_model, extract_teacher, preset
from confirmation_training.binding import bind
from state_empty.probe import Edges
from state_loop import model, recipe
from stream_cast.candidate import require
from stream_cast.replay import adam, exact, gradients
from stream_outer import model as outer
from stream_outer.audit import _measure
from training import objective
from training.train import optimizer
import state_direct
import state_empty
import state_speed
import stream_state

from . import ARMS, GROUP, SEGMENT, TILES, WIDTH, production


def _check(size, width, segment, group, tile):
    require(
        size == "tiny"
        and all(type(n) is int for n in (width, segment, group, tile))
        and (width, segment, group) == (WIDTH, SEGMENT, GROUP)
        and tile in TILES,
        "only the generated tile experiment",
    )


class _Groups(state_speed._Groups):
    pass


class _Tiny(stream_state.CLASSES["both"], _Groups):
    pass


# Only these private copies accept the 512-position cuts needed to cross the
# default CE tile. Keep the original dispatch, prefix checks and aligned head.
_Groups.forward = bind(
    state_speed._Groups.forward,
    _Student=_Tiny,
    outer=SimpleNamespace(check=_check, _CHECKPOINT=outer._CHECKPOINT, _FORWARD=outer._FORWARD),
)
_classes = {"both": _Tiny}
_observe = contextmanager(bind(state_speed.observe.__wrapped__, _CLASSES=_classes))


def student(arm, tile):
    _check("tiny", WIDTH, SEGMENT, GROUP, tile)
    require(arm in ARMS and model.preset(arm, "tiny").ce_chunk == 256, "unexpected student")
    factory = bind(model.make, preset=lambda a, size: replace(model.preset(a, size), ce_chunk=tile))
    build = bind(
        state_speed._build, CLASSES=_classes, model=SimpleNamespace(ARMS=ARMS, make=factory)
    )
    speed = bind(state_speed.make, _build=build)
    direct = bind(state_direct.make, state_speed=SimpleNamespace(make=speed))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return state_empty._install(direct(arm)).train()


class Generated:
    def __init__(self):
        self.rows = [{"answers": []} for _ in range(3)] + [
            {"answers": [(96, 100), (128, 132), (1024, 1027)]}
        ]
        self.ids = torch.randint(96, (4, WIDTH), generator=torch.Generator().manual_seed(44))
        self.ids[:, 124:132] = self.ids[:, 16:24]
        self.ids[1::2].reshape(2, -1, 8)[:, :, 1:] = 44
        self.mask = torch.zeros_like(self.ids, dtype=torch.bool)
        for start, end in self.rows[3]["answers"]:
            self.mask[3, start:end] = True
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(173)
            teacher = build_model(preset("tiny")).eval().requires_grad_(False)
            self.teacher = extract_teacher(teacher, self.ids)

    def get(self, index):
        return self.ids[index].numpy(), self.mask[index].numpy()


class Trace(Edges):
    """Keep tiny BF16 products that actually feed a direct padded gradient."""

    def __init__(self, net):
        super().__init__(net)
        self.logits, self.features, self.inputs, self.parts = [], [], {}, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = super().__torch_dispatch__(func, types, args, kwargs)
        if func is torch.ops.aten.mm.default:
            if not self.backward and args[1].shape == self.shape[::-1]:
                require(out.dtype == torch.bfloat16, "expected BF16 logits")
                self.logits.append(out.detach().clone())
                if len(out):
                    self.features.append(args[0].detach().clone())
            if self.backward and out.shape == self.shape:
                self.inputs[out.data_ptr()] = tuple(x.detach().clone() for x in args[:2])
        if (
            self.backward
            and func is torch.ops.aten.new_empty.default
            and args[0].shape == self.shape
            and out.shape == self.full
            and out.dtype == torch.float32
        ):
            self.parts.append((*self.inputs.pop(args[0].data_ptr()), args[0].detach().clone()))
        return out

    def finish(self, lease, cuts, tile):
        sizes = [min(tile, n - i) for n in cuts for i in range(0, max(1, n), tile)]
        n, nonempty = len(sizes), len(sizes) - cuts.count(0)
        require(
            self.calls == [1, 0]
            and lease.casts == lease.backward == 1
            and lease.forward == lease.replay == n
            and lease.projections == 2 * sum(cuts)
            and [x.size(0) for x in self.logits] == sizes
            and [stage["vocabulary_shape_mm"] for stage in self.ops] == [n, n]
            and self.derivatives == Counter(nonempty=nonempty)
            and self.empty_products == 0
            and self.edges
            == Counter(
                direct=nonempty,
                direct_copy=nonempty,
                tail_zero=nonempty,
                result_bytes=4 * nonempty * self.full[0] * self.full[1],
            )
            and sorted(x.size(1) for x, y, z in self.parts) == sorted(s for s in sizes if s),
            "projection or derivative counts changed",
        )
        # Restore target order before computing the all-target BF16 reference.
        # Confirm the feature sequence with the observed forward products.
        left, right, products = zip(*reversed(self.parts))
        exact(self.features, list(right), "derivative features in original order")
        a, b = torch.cat(left, 1), torch.cat(right, 0)
        require(a.dtype == b.dtype == torch.bfloat16, "expected BF16 derivative inputs")
        whole = a @ b
        precise = a.double() @ b.double()
        tiled = torch.stack(products).double().sum(0)
        return (
            dict(forward=n, replay=n, derivatives=nonempty, targets=sum(cuts)),
            torch.cat(self.logits),
            tiled,
            whole,
            precise,
        )


def _gradient(net):
    return {k: v.clone() for k, v in gradients(net).items() if v is not None}


def trial(arm, tile, data):
    net = student(arm, tile)
    cfg = recipe.Recipe(**recipe.design(arm))
    batch = objective.Batch.from_rows(data.rows, WIDTH)
    opt = optimizer(net, False)
    for group in opt.param_groups:
        group["lr"] = cfg.lr(1, 524288)
    initial = {k: p.detach().clone() for k, p in net.named_parameters() if p.requires_grad}
    rows = []
    for members in objective.placements(data.rows, 0, 1, False):
        (i,) = members
        args, linked, seeds = objective.inputs(data, 0, members, 1, torch.device("cpu"), cfg)
        cuts = [int(x.sum()) for x in args[-1].flatten().split(SEGMENT)]
        require(cuts == ([8, 0, 3] if i == 3 else [512, 512, 32]), "unexpected target placement")
        meter = Trace(net)
        sparse = {}
        hooks = []
        if i == 3:
            for name, p in net.named_parameters():
                if p.requires_grad:
                    hooks.append(
                        p.register_hook(lambda g, k=name: sparse.update({k: g.detach().clone()}))
                    )
        try:
            with _observe(net) as events, state_empty.row_scope(net) as lease, _measure(net, meter):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = net(
                        *args,
                        segment=SEGMENT,
                        group=GROUP,
                        seeds=seeds,
                        teacher=data.teacher[i : i + 1],
                    )
                    loss, stats = objective.combine(out, linked, batch, cfg, 1)
                meter.backward = True
                loss.backward()
        finally:
            for hook in hooks:
                hook.remove()
        require(
            events.forward == [0, 512, 1024]
            and sorted(events.backward) == events.forward
            and not events.group_replay
            and not events.nested
            and out[-1].detach().item() > 0,
            "changed replay or teacher",
        )
        counts, logits, tiled, whole, precise = meter.finish(lease, cuts, tile)
        rows.append(
            dict(
                work=counts,
                logits=logits,
                stats=stats,
                loss=loss.detach(),
                tiled=tiled,
                whole=whole,
                precise=precise,
            )
        )
        if i == 2:
            ordinary = _gradient(net)
    raw = _gradient(net)
    exact({k: ordinary[k] + sparse[k] for k in raw}, raw, "serial accumulation")
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    clipped = _gradient(net)
    opt.step()
    adam(net, opt, 1)
    update = {k: p.detach() - initial[k] for k, p in net.named_parameters() if p.requires_grad}
    moments = {
        key: {k: opt.state[p][key] for k, p in net.named_parameters() if p.requires_grad}
        for key in ("exp_avg", "exp_avg_sq")
    }
    return dict(
        initial=initial,
        rows=rows,
        ordinary=ordinary,
        sparse=sparse,
        raw=raw,
        norm=float(norm),
        clipped=clipped,
        update=update,
        **moments,
    )


def metrics(reference, candidate):
    """Compare scalar entries in FP64, including the tied input/output tensor."""
    if isinstance(reference, dict):
        require(reference.keys() == candidate.keys(), "parameter roster mismatch")
        for k in reference:
            require(reference[k].shape == candidate[k].shape, "parameter shape mismatch")
        reference, candidate = (
            torch.cat([d[k].flatten() for k in sorted(d)]) for d in (reference, candidate)
        )
    require(reference.shape == candidate.shape and reference.numel() > 0, "vector shape mismatch")
    x, y = (v.double().flatten() for v in (reference, candidate))
    require(bool(torch.isfinite(x).all() and torch.isfinite(y).all()), "nonfinite comparison")
    a, b = x.norm().item(), y.norm().item()
    diff = y - x
    cosine = (x @ y).item() / (a * b) if a and b else None
    return dict(
        relative_l2=diff.norm().item() / a if a else None,
        norm_ratio=b / a if a else None,
        cosine=max(-1.0, min(1.0, cosine)) if cosine is not None else None,
        max_abs=diff.abs().max().item(),
        changed=int((x != y).sum()),
        sign_flips=int(((x * y) < 0).sum()),
    )


def profile(rows):
    counts = Counter()
    for row in rows:
        counts.update(row["work"])
    stats = torch.stack([r["stats"] for r in rows]).double().sum(0)
    result = dict(
        work=dict(counts),
        objective=sum(float(x["loss"]) for x in rows),
        nll=(stats[0] + stats[1]).item() / counts["targets"],
    )
    for key in ("whole", "precise"):
        # Keep the row axis. Do not let cancellation across rows hide differences.
        result["output_edge_vs_" + key] = metrics(
            torch.stack([row[key] for row in rows]), torch.stack([row["tiled"] for row in rows])
        )
    return result


def compare(base, other):
    exact(base["initial"], other["initial"], "student initialization")
    result = {}
    for label, sl in (("ordinary", slice(0, 3)), ("sparse", slice(3, 4))):
        a, b = base["rows"][sl], other["rows"][sl]
        require(len(a) == len(b) == (3 if label == "ordinary" else 1), "unmatched rows")
        for x, y in zip(a, b, strict=True):
            exact(x["stats"][2:], y["stats"][2:], "router, teacher and mass")
        logits = metrics(torch.cat([r["logits"] for r in a]), torch.cat([r["logits"] for r in b]))
        before, after = profile(a), profile(b)
        result[label] = dict(
            delta_objective=after["objective"] - before["objective"],
            delta_nll=after["nll"] - before["nll"],
            max_row_loss_abs=max(
                abs(float(x["loss"]) - float(y["loss"])) for x, y in zip(a, b, strict=True)
            ),
            logits_max_abs=logits["max_abs"],
            logits_changed=logits["changed"],
            gradient=metrics(base[label], other[label]),
            tied_table=metrics(base[label]["table.weight"], other[label]["table.weight"]),
            output_edge=metrics(
                torch.stack([r["tiled"] for r in a]), torch.stack([r["tiled"] for r in b])
            ),
        )
        if label == "sparse":
            exact(a, b, "single-tile sparse rows")
            exact(base[label], other[label], "sparse gradient")
    for name in ("raw", "clipped", "update", "exp_avg", "exp_avg_sq"):
        result[name] = metrics(base[name], other[name])
    result["table_gradient"] = metrics(base["raw"]["table.weight"], other["raw"]["table.weight"])
    result["table_update"] = metrics(
        base["update"]["table.weight"], other["update"]["table.weight"]
    )
    return result


def study(arm, data):
    trials = {n: trial(arm, n, data) for n in TILES}
    return dict(
        measurements={
            str(n): dict(
                ordinary=profile(t["rows"][:3]),
                sparse=profile(t["rows"][3:]),
                norm_before_clip=t["norm"],
            )
            for n, t in trials.items()
        },
        contrasts={
            f"{a}_to_{b}": compare(trials[a], trials[b]) for a, b in ((128, 256), (256, 512))
        },
    )


def run():
    require(
        torch.get_num_threads() == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "one CPU thread only",
    )
    data = Generated()
    original = (data.ids.clone(), data.mask.clone(), data.teacher.clone())
    results = {arm: study(arm, data) for arm in ARMS}
    exact(original, (data.ids, data.mask, data.teacher), "frozen inputs")
    return dict(
        cpu_generated_bf16=dict(
            torch=str(torch.__version__),
            width=WIDTH,
            segment=SEGMENT,
            group=GROUP,
            tiles=TILES,
            ordinary=3,
            sparse=1,
            seed=42,
        ),
        students=results,
        theoretical_200m={
            str(w): {str(t): production(w, t) for t in (256, 512)} for w in (131072, 262144, 524288)
        },
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
