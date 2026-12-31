"""Separate the second query at every native call, using the unchanged writer."""

import numpy as np
import torch

from donor_65.members import require
from donor_65.score import read


class First:
    def __init__(self, reader, key):
        self.reader = reader
        self.option = key

    def __getattr__(self, attr):
        return getattr(self.reader, attr)

    def prepare(self, *args, diagnostics, **kwargs):
        require(
            diagnostics == {} and self.option in ("rounds", "no_feedback"),
            "expected unforced native path",
        )
        diagnostics[self.option] = 1 if self.option == "rounds" else True
        return self.reader.prepare(*args, diagnostics=diagnostics, **kwargs)


def native(model, x, prefix, audit):
    pages, loss, support = read(model, x, prefix)
    direct = read(First(model, "no_feedback"), x, prefix)
    require(
        torch.equal(pages, direct[0]) and torch.equal(support, direct[2]),
        "addresses changed",
    )
    if audit:
        alternate = read(First(model, "rounds"), x, prefix)
        require(
            all(torch.equal(a, b) for a, b in zip(direct, alternate, strict=True)),
            "one-round interventions disagree",
        )
    return pages, loss, direct[1]


class ObserveZero:
    """Capture the exact tensors passed to the decoder after linear removal."""

    def __init__(self, reader):
        self.reader = reader
        self.packet = None

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def prepare(self, *args, diagnostics, **kwargs):
        require(
            diagnostics.get("no_linear") is True and "force" in diagnostics,
            "zero probe needs local addresses",
        )
        result = self.reader.prepare(*args, diagnostics=diagnostics, **kwargs)
        plan, bank, pages = result[:3]
        require(self.packet is None and len(bank) == 6, "expected a single bank")
        self.packet = (plan, pages, *bank[:5], *bank[5])
        require(
            all(isinstance(x, torch.Tensor) for x in self.packet),
            "unexpected decoder tensors",
        )
        return result


def conditions(model, view, past, pair, audit, offset):
    actual, nll, one = native(model, view, past, audit)
    require(bool((pair >= offset // 16).all()), "nonlocal forced read")
    _, forced, _ = read(model, view, past, pair)
    agree = (pair == actual).all(-1).flatten().repeat_interleave(32)
    require(
        torch.equal(nll[:, agree], forced[:, agree]), "identical choices changed losses"
    )
    zero = ObserveZero(model)
    blank = read(zero, view, past, pair, True)
    return torch.cat((nll, forced, blank[None])), one, zero.packet


def differences(left, right):
    """A block is affected if any decoder input changes, even when loss is unchanged."""
    blocks = torch.zeros(8, dtype=torch.bool)
    for u, v in zip(left, right, strict=True):
        require(
            u.shape == v.shape and u.dtype == v.dtype and u.shape[:2] == (1, 8),
            "inconsistent input shape",
        )
        blocks |= (u != v).reshape(8, -1).any(-1)
    return blocks


@torch.inference_mode()
def measure(model, x, *, audit=False, tail=16384):
    """The optional shorter combination is for a generated parity fixture only."""
    require(
        not model.training
        and not model.cfg.hierarchy
        and model.cfg.rounds == 2
        and model.cfg.correction == "surviving"
        and model.cfg.retrieval == "lexical"
        and model.cfg.alignment
        and model.cfg.location == "local"
        and model.cfg.decoder == "ar"
        and x.ndim == 2
        and x.size(0) == 2
        and x.dtype == torch.long
        and x.device.type == "cpu"
        and bool(((0 <= x) & (x < model.cfg.text_vocab)).all())
        and (x.size(1), tail) in ((65536, 16384), (8192, 4096)),
        "unsupported intervention",
    )
    offset = x.size(1) - tail
    held = [x[i : i + 1, -tail:] for i in range(2)]
    recent = []
    assignments = []
    for view in held:
        past = model.commit(view[:, :-256])
        near, nll, one = native(model, view, past, audit)
        zero = read(model, view, past, near, True)
        recent.append((nll, one, zero))
        assignments.append(near + offset // 16)
        del past
    require(
        len(model.encoder) == 1 and model.encoder[0].window == 256,
        "unexpected local writer",
    )
    outcomes = [[None, None, None], [None, None, None]]
    for source in range(2):
        history = x[source : source + 1, :offset]
        left = offset - 4096
        shared = model.commit(history[:, :left]) if left else None
        common = model.commit(history[:, left:], state=shared)
        for dest in (source, 1 - source):
            view = torch.cat((history, held[dest]), dim=1)
            full = model.commit(held[dest][:, :-256], state=common)
            result = conditions(model, view, full, assignments[dest], audit, offset)
            if audit and dest == source:
                check = read(model, view, model.commit(view[:, :-256]))
                require(
                    torch.equal(check[1], result[0][:2]),
                    "staged and direct prefix differ",
                )
            outcomes[dest][source ^ dest] = result
            del full
        # The last 256 tokens of this donated segment now come from the recipient.
        dest = 1 - source
        mixed = torch.cat(
            (
                history[:, left : offset - 256],
                x[dest : dest + 1, offset - 256 : offset],
            ),
            dim=1,
        )
        retained = model.commit(mixed, state=shared)
        view = torch.cat(
            (history[:, : offset - 256], x[dest : dest + 1, offset - 256 :]), dim=1
        )
        full = model.commit(held[dest][:, :-256], state=retained)
        result = conditions(model, view, full, assignments[dest], audit, offset)
        if audit:
            check = read(model, view, model.commit(view[:, :-256]))
            require(torch.equal(check[1], result[0][:2]), "buffered prefill differs")
        outcomes[dest][2] = result
        del shared, common, retained, full
    rows = []
    flags = []
    for i, (nll, one, zero) in enumerate(recent):
        (
            (own, own_one, baseline),
            (swap, swap_one, unprotected),
            (padded, padded_one, protected),
        ) = outcomes[i]
        risk = (assignments[i] * 16 - offset < 255).any(-1).flatten()
        changed = differences(baseline, unprotected)
        buffered = differences(baseline, protected)
        value = torch.cat(
            (nll, zero[None], own, swap, one, own_one, swap_one, padded, padded_one)
        )
        require(
            value.shape == (26, 256)
            and value.dtype == torch.float32
            and torch.isfinite(value).all()
            and (value >= 0).all(),
            "invalid intervention losses",
        )
        rows.append(value.numpy())
        flags.append(torch.stack([risk, changed, buffered]).numpy())
    return np.stack(rows), np.stack(flags)
