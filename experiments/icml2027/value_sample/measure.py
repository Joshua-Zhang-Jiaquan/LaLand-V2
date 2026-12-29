"""Numerical audit for the background entering the S17 decoder."""

from collections import Counter
from dataclasses import dataclass, field

import torch

from value_check.reader import ABSOLUTE, reasons
from .reference import states

METRICS = ("mass_relative", "numerator_per_mass", "normalized_value", "state_l2")
COUNTS = (
    "queries",
    "empty",
    "nonpositive",
    "stage_alarm",
    "mass_alarm",
    "prior_alarm",
    "selected_alarm",
    "union",
    "exceed",
    "miss",
    "nonpositive_miss",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def errors(native, reference):
    """Compare one nonempty background at the entry to the decoder."""
    require(
        native.dtype == torch.float32
        and reference.dtype == torch.float64
        and native.shape == reference.shape
        and native.ndim == 3
        and torch.isfinite(native).all()
        and torch.isfinite(reference).all(),
        "unexpected or nonfinite background",
    )
    x = native.double()
    a = x[..., -1:]
    b = reference[..., -1:]
    require((b > 0).all(), "nonpositive reference")
    delta = x - reference
    normalized = None
    if (a > 0).all():
        normalized = float((x[..., :-1] / a - reference[..., :-1] / b).abs().max())
    return dict(
        mass_relative=float(((a - b).abs() / b).max()),
        numerator_per_mass=float((delta[..., :-1].abs() / b).max()),
        normalized_value=normalized,
        state_l2=float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(reference)),
    )


def summarize(values):
    if not values:
        return {"n": 0}
    items = torch.tensor(values, dtype=torch.float64)
    require(torch.isfinite(items).all() and (items >= 0).all(), "invalid summary")
    pct = torch.quantile(items, torch.tensor([0.5, 0.99], dtype=torch.float64))
    return dict(n=len(values), median=float(pct[0]), p99=float(pct[1]), maximum=float(items.max()))


@dataclass
class Audit:
    counts: Counter = field(default_factory=Counter)
    errors: dict = field(default_factory=lambda: {k: [] for k in METRICS})
    peak: float = 0.0

    def merge(self, other):
        self.counts.update(other.counts)
        self.peak = max(self.peak, other.peak)
        for k in METRICS:
            self.errors[k].extend(other.errors[k])

    def report(self):
        return dict(
            counts={c: self.counts[c] for c in COUNTS},
            peak_abs_value=self.peak,
            errors={k: summarize(v) for k, v in self.errors.items()},
        )

    def observe(self, native, exact, empty, flags):
        self.counts["queries"] += 1
        stage, mass, prior, selected = flags
        alarm = mass or prior or selected
        if empty:
            require(
                not (alarm or stage) and not native.count_nonzero() and not exact.count_nonzero(),
                "empty background",
            )
            self.counts["empty"] += 1
            return
        self.counts.update(
            stage_alarm=int(stage),
            mass_alarm=int(mass),
            prior_alarm=int(prior),
            selected_alarm=int(selected),
            union=int(alarm),
        )
        obs = errors(native, exact)
        for k, v in obs.items():
            if v is not None:
                self.errors[k].append(v)
        score = obs["normalized_value"]
        if score is None:
            self.counts["nonpositive"] += 1
            self.counts["nonpositive_miss"] += int(not alarm)
        elif score > ABSOLUTE:
            self.counts["exceed"] += 1
            self.counts["miss"] += int(not alarm)


def inspect(pos, chosen, keys, values, old, bank):
    state, _, rv, valid, tokens = bank[:5]
    require(
        keys.shape == values.shape
        and keys.device.type == values.device.type == "cpu"
        and state.shape == old.shape
        and keys.size(0) == len(state)
        and chosen.shape == (len(state), len(pos), 2)
        and torch.equal(tokens, (pos[None, :] - (chosen >= 0).sum(-1) - (pos > 0).long()) * 16),
        "wrong background identity",
    )
    report = Audit()
    report.peak = float(values.abs().max())
    for row in range(len(state)):
        sl = slice(row, row + 1)
        flags = reasons(state[sl], old[sl], rv[sl], valid[sl], tokens[sl])
        before = old[sl, ..., -1].abs()
        stage = (state[sl, ..., -1] <= before * (16 * torch.finfo(torch.float32).eps)).any(
            (-2, -1)
        ) & (tokens[sl] > 0)
        marks = torch.stack((stage, *flags), -1)[0].tolist()
        exact = states(keys[row], values[row], pos, chosen[row])
        for candidate, reference, cnt, f in zip(
            state[row], exact, tokens[row].tolist(), marks, strict=True
        ):
            report.observe(candidate, reference, cnt == 0, f)
    return report
