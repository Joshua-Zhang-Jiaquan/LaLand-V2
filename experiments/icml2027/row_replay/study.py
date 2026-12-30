"""Preserve the sixteen-slot order, global normalization and one fixed reduction."""

from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from architecture import Model, preset
from data import check
from stream_update.state import fingerprint, state
from training import objective, train
from transfer_qualify.fixture import Generated, SyntheticTargets

WIDTH, SEGMENT, CHUNK = 256, 64, 13
WORLD, SEED = 8, 25076
ORDER = (0, 4, 1, 2, 3, 5, 6, 7, 8, 9, 12, 10, 11, 13, 14, 15)
CELLS = ("serial_nested", "serial_reduced", "paired_nested", "paired_reduced")
STATS = ("plain", "answers", "router", "state", "mass")


class BatchView:
    """Present pairs with 0, 1 or 2 linked rows without altering the trainer's slot keys."""

    def __init__(self, vocab):
        check(sorted(ORDER) == list(range(16)), "invalid source permutation")
        self.data = Generated(width=WIDTH, vocabulary=vocab)
        self.rows = [self.data.rows[i] for i in ORDER]

    def get(self, i):
        return self.data.get(ORDER[i])


def groups(rows, rank, paired):
    check(type(rank) is int and 0 <= rank < WORLD and type(paired) is bool, "invalid placement")
    serial = objective.placements(rows, rank, WORLD, False)
    check(serial == [[rank], [rank + WORLD]], "different streamed order")
    return [[rank, rank + WORLD]] if paired else serial


def setup(decoder):
    check(decoder in ("diffusion", "ar"), "unsupported decoder")
    cfg = preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        hierarchy=decoder == "diffusion",
        refinement="deterministic",
        rounds=2,
        decoder=decoder,
        ce_chunk=CHUNK,
    )
    check(cfg.copy_dim == 0 and cfg.loops == 1, "different generated model")
    recipe = SimpleNamespace(
        seed=45,
        model="research",
        architecture=asdict(cfg),
        answer_norm=True,
        answer_weight=0.05,
        router_norm=True,
        router_weight=0.0,
        state_weight=0.0,
    )
    return cfg, recipe, BatchView(cfg.text_vocab)


class Work(TorchDispatchMode):
    """Observe actual dispatched products. No FLOP extrapolation to other operators."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func._schema.name in ("aten::mm", "aten::bmm", "aten::addmm"):
            a, b = args[-2:]
            self.counts["matmuls"] += 1
            self.counts["matrix_flops"] += 2 * a.numel() * b.size(-1)
        return result


class Student(Model):
    """Hold policy=None even in reduced mode, avoiding the cached vocabulary branch."""

    def __init__(self, cfg, reduced):
        super().__init__(cfg)
        self.reduced = reduced
        self.forward_pass = False
        self.counters = {}
        self.chosen = []
        self.dtypes = set()
        self.projection_dtypes = set()
        self.write_kv.register_forward_hook(self._observe)

    def _observe(self, module, inputs, result):
        self.projection_dtypes.add(result.dtype)

    def _segment(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        check(ck and policy is None, "different stream policy")
        return super()._segment(
            ids, mask, t, weight, past, offset, not self.reduced, evidence, teacher, seeds, None
        )

    def prepare(self, *args, **kwargs):
        result = super().prepare(*args, **kwargs)
        if self.forward_pass:
            self.chosen.append(result[2].detach().clone())
        return result

    def _ce(self, h, y, cache=None):
        check(cache is None and len(y) <= CHUNK, "different CE cache or chunk")
        phase = "forward" if self.forward_pass else "backward"
        self.counters[phase]["ce_entries"] += 1
        self.counters[phase]["ce_positions"] += len(y)
        self.counters[phase]["empty_calls"] += int(len(y) == 0)
        return super()._ce(h, y, cache)

    def denoise(self, *args, **kwargs):
        result = super().denoise(*args, **kwargs)
        if self.forward_pass:
            # Output activations may be promoted by FP32 residuals. Observe the context too.
            self.dtypes.add((torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu")))
        return result


def _record_inputs(slot_inputs, indices, rows, linked, seeds):
    for j, i in enumerate(indices):
        check(i not in slot_inputs and seeds[j] == 45 + 64 + i, "wrong slot seed")
        sample = {k: t[j] for k, t in zip(("ids", "mask", "timestep", "weight"), rows, strict=True)}
        sample["linked"] = linked[j]
        sample["seed"] = torch.tensor(seeds[j])
        slot_inputs[i] = fingerprint(sample)


def _grads(model):
    check(
        all((p.grad is not None) == p.requires_grad for p in model.parameters()),
        "missing trainable gradient",
    )
    return {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.requires_grad}


def _reduce(ranks):
    check(
        len(ranks) == WORLD and all(r.keys() == ranks[0].keys() for r in ranks),
        "incomplete simulated world",
    )
    result = {}
    for k in ranks[0]:
        parts = [rank[k] for rank in ranks]
        check(all(x is not None for x in parts), "missing trainable gradient")
        result[k] = torch.stack(parts).sum(0) / WORLD
    return result


def _group(model, group, recipe, bundle, batch, indices, bf16, log):
    rows, linked, seeds = objective.inputs(bundle, 0, indices, 1, torch.device("cpu"), recipe)
    _record_inputs(log.inputs, indices, rows, linked, seeds)
    model.chosen.clear()
    options = SyntheticTargets(model.cfg, None)(bundle, indices, rows, seeds)
    model.forward_pass = True
    with (
        Work() as forward,
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False, enabled=bf16),
    ):
        output = model(*rows, segment=SEGMENT, group=group, ck=True, policy=None, **options)
        loss, stat = objective.combine(output, linked, batch, recipe, WORLD)
    model.forward_pass = False
    check(torch.isfinite(loss) and len(model.chosen) == WIDTH // SEGMENT, "bad forward")
    route = torch.cat(model.chosen, dim=1)
    check(route.shape == (len(indices), WIDTH // 32, 2), "wrong page pairs")
    for j, i in enumerate(indices):
        log.route[i] = route[j].clone()
        for key, col in zip(
            ("ce", "route", "state"), (output[0], output[1], output[3]), strict=True
        ):
            log.scores[f"{key}.{i}"] = col[j].detach().clone()
    with Work() as backward:
        loss.backward()
    for phase, work in (("forward", forward), ("backward", backward)):
        model.counters[phase].update(work.counts)
        model.counters[phase]["calls"] += 1
    return stat


def run(cell, decoder, bf16, group):
    check(
        cell in CELLS and type(bf16) is bool and type(group) is int and group in (2, 4),
        "unregistered cell",
    )
    check(
        torch.get_num_threads() == 1
        and not torch.cuda.is_initialized()
        and torch.get_default_device().type == "cpu",
        "CPU only",
    )
    cfg, recipe, view = setup(decoder)
    batch = objective.Batch.from_rows(view.rows, WIDTH)
    check(
        batch.size == 16 and batch.plain == 12 and batch.labels == 32, "changed global denominator"
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(SEED)
        model = Student(cfg, cell.endswith("_reduced")).train()
    model.counters = {
        k: Counter(ce_entries=0, ce_positions=0, empty_calls=0) for k in ("forward", "backward")
    }
    opt = train.optimizer(model, False)
    log = SimpleNamespace(inputs={}, scores={}, route={})
    local, stats = [], []
    start = fingerprint(model.state_dict())
    for rank in range(WORLD):
        model.zero_grad(set_to_none=True)
        stat = torch.zeros(5)
        for ix in groups(view.rows, rank, cell.startswith("paired_")):
            stat += _group(model, group, recipe, view, batch, ix, bf16, log)
        local.append(_grads(model))
        stats.append(stat)
    check(model.dtypes == {(bf16, torch.bfloat16)}, "wrong compute precision")
    check(
        model.projection_dtypes == {torch.bfloat16 if bf16 else torch.float32},
        "unexpected projection arithmetic",
    )
    reduced = _reduce(local)
    model.zero_grad(set_to_none=True)
    params = dict(model.named_parameters())
    for k, grad in reduced.items():
        params[k].grad = grad.clone()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    clipped = _grads(model)
    opt.step()
    state(model, opt, 1, True)
    components = torch.stack(stats).sum(0)
    check(torch.isfinite(components).all(), "invalid sufficient statistics")
    values = batch.report(components.tolist(), recipe)
    tensors = dict(
        scores=log.scores,
        statistics=dict(zip(STATS, components.unbind(), strict=True)),
        local_gradients={f"{i}.{k}": x for i, r in enumerate(local) for k, x in r.items()},
        gradients=reduced,
        clipped=clipped,
        weights={k: p.detach() for k, p in params.items()},
        moments={
            f"{k}.{name}": v
            for k, p in params.items()
            if p.requires_grad
            for name, v in opt.state[p].items()
        },
    )
    route = torch.stack([log.route[i] for i in range(16)])
    return SimpleNamespace(
        tensors=tensors,
        route=route,
        inputs=[log.inputs[i] for i in range(16)],
        initial=start,
        work=model.counters,
        stats=values,
        norm=float(norm),
    )
