"""One synthetic optimizer update. No file, checkpoint or distributed access."""

from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from architecture import Model, build_model, extract_teacher, preset
from cycle_four import campaign, model, replay
from data import Bundle, check
from row_replay.study import WORLD, _grads, _reduce, groups
from state_loop import model as predictive, recipe
from stream_cast.replay import exact
from stream_update.state import fingerprint, state
from training import objective, train

ARMS = ("P2", "D2", "F2")
WIDTH, SEGMENT, GROUP = 768, 256, 2
STEP = 10883
LINKED = (6, 7, 8, 9)
CELLS = ("native", "serial", "paired", "split")


def generated():
    """Use a tiny teacher once per clean slot. Keep its detached targets across comparisons."""
    view = object.__new__(Bundle)
    view.x = np.random.default_rng(901).integers(0, 96, (16, WIDTH), dtype=np.uint32)
    view.rows = []
    for slot, x in enumerate(view.x):
        if slot in LINKED:
            # Two historical hints. The first two segments have no active linked CE.
            answers = [(544, 547), (704, 708)]
            for source, (a, b) in zip((16, 112), answers, strict=True):
                x[a - 8 : b] = x[source : source + 8 + b - a]
            view.rows.append(dict(task="related", answers=answers))
        else:
            # Stress the actual norm clip while keeping row-specific content.
            x.reshape(-1, 8)[:, 1:] = 44
            view.rows.append(dict(task="plain", answers=[]))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(173)
        teacher = build_model(preset("tiny")).eval().requires_grad_(False)
        ids = torch.tensor(view.x, dtype=torch.long)
        target = torch.cat([extract_teacher(teacher, x) for x in ids.split(1)], dim=0)
    batch = objective.Batch.from_rows(view.rows, WIDTH)
    check(
        (batch.size, batch.plain, batch.labels) == (16, 12, 28) and not target.requires_grad,
        "fixture drift",
    )
    return SimpleNamespace(view=view, target=target, batch=batch)


def machine(arm):
    check(arm in ARMS, "unregistered arm")
    make, identity = (model.make, campaign) if arm == "F2" else (predictive.make, recipe)
    cfg = identity.Recipe(**identity.design(arm))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.seed)
        net = make(arm, "tiny").train()
    check(
        net.cfg.ce_chunk == 256 and cfg.state_weight == (0.0 if arm == "F2" else 0.01),
        "wrong recipe",
    )
    return net, cfg


def inputs(case, cfg, indices):
    rows, linked, seeds = objective.inputs(case.view, 0, indices, STEP, torch.device("cpu"), cfg)
    check(seeds == [42 + 64 * STEP + j for j in indices], "incorrect global slot seed")
    teacher = case.target[indices] if cfg.state_weight else None
    return rows, linked, seeds, teacher


def identities(values):
    rows, linked, seeds, teacher = values
    records = []
    for j, seed in enumerate(seeds):
        fields = {name: x[j] for name, x in zip(("ids", "mask", "t", "weight"), rows, strict=True)}
        if teacher is not None:
            fields["teacher"] = teacher[j]
        records.append(fingerprint(dict(fields, seed=torch.tensor(seed), linked=linked[j])))
    return records


class _ExplicitCuts:
    """In the tail control alone, provide Tensor.split with two explicit sizes."""

    def __init__(self, net):
        self.net = net
        self.cfg = SimpleNamespace(**{**vars(net.cfg), "ce_chunk": (7, 256)})

    def __getattr__(self, name):
        return getattr(self.net, name)


class Observe:
    """Instrument only the current tiny instance, including its checkpoint replay."""

    def __init__(self, net, values, recut=False):
        self.net = net
        self.recut = recut
        self.rows, self.linked, self.seeds, self.teacher = values
        self.cost = Counter()
        self.routes = []
        self.targets = []
        self.phase = "forward"
        self.segment, self.prepare, self.ce = net._segment, net.prepare, net._ce

    def enter(self, stack):
        for name, fn in (("_segment", self.visit), ("prepare", self.read), ("_ce", self.project)):
            stack.enter_context(patch.object(self.net, name, fn))

    def visit(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        check(
            ck is True and policy is None and evidence is None and seeds == self.seeds,
            "streaming or seed mutation",
        )
        cut = slice(offset, offset + SEGMENT)
        section = slice(offset // 32, (offset + SEGMENT) // 32)
        x, m, level, w = self.rows
        check(
            all(
                torch.equal(a, b)
                for a, b in zip(
                    (ids, mask, t, weight),
                    (x[:, cut], m[:, section], level[:, section], w[:, section]),
                    strict=True,
                )
            ),
            "slot mix",
        )
        check(
            (teacher is None and self.teacher is None)
            or (
                self.teacher is not None
                and teacher is not None
                and not teacher.requires_grad
                and torch.equal(teacher.flatten(1, 2), self.teacher[:, cut])
            ),
            "teacher mix",
        )
        self.cost[self.phase + "_segments"] += 1
        call = self.segment
        if self.recut and offset == 2 * SEGMENT:
            check(
                call.__func__ is Model._segment and weight.sum((1, 2)).tolist() == [7, 256],
                "bad cut control",
            )
            call = Model._segment.__get__(_ExplicitCuts(self.net))
        return call(ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy)

    def project(self, h, y, cache=None):
        check(cache is None and len(y) <= 256, "unexpected cache or tile")
        self.cost[self.phase + "_ce"] += 1
        self.cost[self.phase + "_targets"] += len(y)
        self.cost[self.phase + "_empty"] += int(len(y) == 0)
        if self.phase == "forward":
            self.targets.append(y.detach().clone())
        return self.ce(h, y, cache)

    def read(self, *args, **kwargs):
        out = self.prepare(*args, **kwargs)
        if self.phase == "forward":
            self.routes.append(out[2].detach().clone())
        return out

    def finish(self):
        self.phase = "backward"
        ids, _, _, weight = self.rows
        active = weight.flatten(1).bool()
        expected = [
            part[w] for part, w in zip(ids.split(SEGMENT, 1), active.split(SEGMENT, 1), strict=True)
        ]
        check(
            len(self.routes) == WIDTH // SEGMENT
            and torch.equal(torch.cat(self.targets), torch.cat(expected)),
            "changed selected targets or missing route",
        )
        lengths = [(len(t),) if len(t) <= 256 else (256, len(t) - 256) for t in expected]
        if self.recut:
            lengths[-1] = (7, 256)
        check(
            [len(t) for t in self.targets] == [v for parts in lengths for v in parts],
            "unexpected CE boundaries",
        )
        return torch.cat(self.routes, 1)


def call(net, cfg, batch, values, *, record=True, take=None, recut=False):
    """Split is a diagnostic. Forward the pair again for each separate scalar loss."""
    rows, linked, seeds, teacher = values
    observer = Observe(net, values, recut)
    with ExitStack() as stack:
        if record:
            observer.enter(stack)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            out = net(
                *rows,
                segment=SEGMENT,
                group=GROUP,
                ck=True,
                policy=None,
                teacher=teacher,
                seeds=seeds,
            )
            ce, route, mass, aux = out
            if take is None:
                loss, stat = objective.combine(out, linked, batch, cfg, WORLD)
            else:
                selected = slice(take, take + 1)
                measured = (ce[selected], route[selected], mass, aux[selected])
                loss, stat = objective.combine(measured, linked[selected], batch, cfg, WORLD)
        pages = observer.finish() if record else None
        loss.backward()
    if record:
        check(
            observer.cost["backward_segments"] > observer.cost["forward_segments"],
            "no group replay",
        )
    return torch.stack([ce, route, aux], 1).detach(), pages, stat, observer.cost


def run(case, arm, cell):
    check(cell in CELLS, "unregistered shape")
    net, cfg = machine(arm)
    opt = train.optimizer(net, False)
    for group in opt.param_groups:
        group["lr"] = cfg.lr(STEP, replay.TOKENS[STEP])
    initial = state(net, opt, 0, False)
    scores, chosen, slots = {}, {}, {}
    stats, local, work = [], [], Counter()
    for rank in range(WORLD):
        net.zero_grad(set_to_none=True)
        stat = torch.zeros(5)
        for indices in groups(case.view.rows, rank, cell in ("paired", "split")):
            values = inputs(case, cfg, indices)
            for i, key in zip(indices, identities(values), strict=True):
                check(i not in slots, "duplicate slot")
                slots[i] = key
            for take in (0, 1) if cell == "split" else (None,):
                output, pages, chunk, counts = call(
                    net, cfg, case.batch, values, record=cell != "native", take=take
                )
                stat += chunk
                work.update(counts)
                for j, i in enumerate(indices):
                    if take == 1:
                        exact((output[j], pages[j]), (scores[i], chosen[i]), "split forward")
                    else:
                        scores[i] = output[j].clone()
                        if pages is not None:
                            chosen[i] = pages[j].clone()
        stats.append(stat)
        local.append(_grads(net))
    grad = _reduce(local)
    net.zero_grad(set_to_none=True)
    params = dict(net.named_parameters())
    for key, g in grad.items():
        params[key].grad = g.clone()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    check(norm > 1, "clip stress not activated")
    clipped = _grads(net)
    opt.step()
    final = state(net, opt, 1, True)
    check(final["model"] != initial["model"], "no optimizer step")
    values = torch.stack([scores[i] for i in range(16)])
    stats = torch.stack(stats).sum(0)
    check(
        torch.isfinite(values).all()
        and torch.isfinite(stats).all()
        and ((values[:, 2] > 0).all() if cfg.state_weight else not values[:, 2].any()),
        "invalid outputs",
    )
    return SimpleNamespace(
        slots=slots,
        initial=initial,
        final=final,
        work=dict(work),
        scores=values,
        pages=torch.stack([chosen[i] for i in range(16)]) if chosen else None,
        stats=stats,
        local=local,
        norm=float(norm),
        lr=opt.param_groups[0]["lr"],
        arrays=dict(
            gradient=grad,
            clipped=clipped,
            weights={k: p.detach() for k, p in params.items() if p.requires_grad},
            **{
                name: {k: opt.state[p][name] for k, p in params.items() if p.requires_grad}
                for name in ("exp_avg", "exp_avg_sq")
            },
        ),
    )


def isolation(case, arm):
    """Change just the partner's tokens, seed and optional teacher. Select only the held loss."""
    net, cfg = machine(arm)
    tests = 0
    for rank in (0, 2, 6):
        slots = groups(case.view.rows, rank, True)[0]
        values = inputs(case, cfg, slots)
        for keep in (0, 1):
            other = 1 - keep
            rows, linked, seeds, target = values
            changed = rows[0].clone()
            changed[other] = (changed[other] + 13) % 96
            noise = seeds.copy()
            noise[other] += 19
            if target is not None:
                target = target.clone()
                target[other].neg_()
            modified = ((changed, *rows[1:]), linked, noise, target)

            def evaluate(one):
                net.zero_grad(set_to_none=True)
                out, pages, _, _ = call(net, cfg, case.batch, one, take=keep)
                return out[keep], pages[keep], _grads(net), out[other, 0]

            before, after = evaluate(values), evaluate(modified)
            exact(before[:2], after[:2], "row isolation")
            check(
                all(torch.equal(v, after[2][k]) for k, v in before[2].items()),
                "partner affected selected gradients",
            )
            check(before[3] != after[3], "ineffective partner mutation")
            tests += 1
    return tests


def cut_control(case, arm, ref, split):
    """Only on the two linked-first ranks, preserve the serial projection boundary."""
    net, cfg = machine(arm)
    result = {}
    for label, takes in (("paired", (None,)), ("split", (0, 1))):
        local = {}
        for rank in (6, 7):
            indices = groups(case.view.rows, rank, True)[0]
            values = inputs(case, cfg, indices)
            check(identities(values) == [ref.slots[i] for i in indices], "tail inputs")
            net.zero_grad(set_to_none=True)
            for take in takes:
                out, pages, _, _ = call(net, cfg, case.batch, values, take=take, recut=True)
                exact(
                    (out, pages),
                    (split.scores[indices], split.pages[indices]),
                    "changed tail forward",
                )
            local[rank] = _grads(net)
        result[label] = local
    return result
