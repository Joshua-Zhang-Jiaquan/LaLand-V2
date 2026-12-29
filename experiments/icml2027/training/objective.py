"""One global denominator per loss, independent of rank imbalance or row packing."""

from dataclasses import dataclass

import torch
from data import check
from model import corruption


@dataclass(frozen=True)
class Batch:
    width: int
    size: int
    plain: int
    labels: int

    @classmethod
    def from_rows(cls, rows, width):
        count = sum(bool(r["answers"]) for r in rows)
        labels = sum(b - a for r in rows for a, b in r["answers"])
        check(count * 4 == len(rows) and labels > 0, "unbalanced batch")
        return cls(width, len(rows), len(rows) - count, labels)

    def coefficients(self, recipe):
        return (
            (1 - recipe.answer_weight) / (self.plain * self.width),
            recipe.answer_weight / self.labels / (1 if recipe.answer_norm else self.width),
            recipe.router_weight / self.size / (1 if recipe.router_norm else self.width),
            recipe.state_weight / self.size,
        )

    def report(self, stat, recipe):
        plain, linked, router, state, mass = stat
        return dict(
            denoise=plain / (self.plain * self.width),
            answers=linked / self.labels,
            router=router / self.size,
            state_loss=state / self.size,
            background=mass / self.size,
            objective=sum(a * b for a, b in zip(stat[:4], self.coefficients(recipe), strict=True)),
            answer_count=self.labels,
        )


def combine(result, linked, batch, recipe, world):
    ce, route, mass, *state = result
    check(ce.numel() == route.numel() == len(linked), "row losses missing")
    ce = ce.flatten()
    row_plain = ~linked
    plain = (ce * row_plain).sum()
    answers = (ce * linked).sum()
    components = torch.stack(
        (plain, answers, route.sum(), state[0].sum() if state else ce.new_zeros(()))
    )
    loss = (components * ce.new_tensor(batch.coefficients(recipe))).sum() * world
    return loss, torch.cat((components.detach(), mass.detach().mean().view(1) * len(linked)))


def placements(rows, rank, world, packed):
    check(len(rows) % world == 0, "incomplete world")
    if not packed:
        return [[i] for i in range(rank, len(rows), world)]
    plain = [i for i, r in enumerate(rows) if not r["answers"]]
    linked = [i for i, r in enumerate(rows) if r["answers"]]
    check(len(plain) == 3 * world and len(linked) == world, "invalid packing")
    return [plain[rank::world] + [linked[rank]]]


def inputs(bundle, begin, indices, step, device, recipe):
    """Match original per-row RNG, including rank changes and the post-screen cursor."""
    samples = [bundle.get(begin + j) for j in indices]
    x, a = [
        torch.stack([torch.from_numpy(v) for v in group]).to(device)
        for group in zip(*samples, strict=True)
    ]
    linked = a.any(-1)
    seeds = [recipe.seed + 64 * step + j for j in indices]
    fn = corruption
    opts = {}
    if recipe.model == "research":
        from architecture import corruption as fn

        opts = {"decoder": recipe.architecture.get("decoder", "diffusion")}
    elif recipe.model == "controls":
        from controls import corruption as fn

        opts = {"decoder": "ar"}
    chunks = [fn(x[i : i + 1], a[i : i + 1], seed, **opts) for i, seed in enumerate(seeds)]
    return (x, *(torch.cat(z) for z in zip(*chunks, strict=True))), linked, seeds
