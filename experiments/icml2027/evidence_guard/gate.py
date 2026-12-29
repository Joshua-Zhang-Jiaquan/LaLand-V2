"""A parameter-free veto over a complete address proposal and the last visible page."""

from typing import NamedTuple
import torch
from chain_pointer.reader import Prediction

RULES = ("complete", "majority", "any_visible")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Decision(NamedTuple):
    complete: torch.Tensor
    visible_count: torch.Tensor
    accepted: torch.Tensor


def decide(visible, proposed, rule="majority"):
    """One ID-equality test per proposed slot and visible location. No task inputs."""
    require(rule in RULES, "unsupported fixed rule")
    require(
        all(
            type(t) is torch.Tensor
            and t.device.type == "cpu"
            and t.dtype == torch.long
            and t.ndim == 2
            and t.numel() > 0
            for t in (visible, proposed)
        )
        and len(visible) == len(proposed)
        and (visible >= 0).all()
        and (proposed >= -1).all(),
        "use a nonempty CPU batch of integer IDs",
    )
    valid = (proposed >= 0).all(1)
    count = (visible[:, None, :] == proposed[:, :, None]).any(-1).sum(-1)
    if rule == "majority":
        accept = valid & (2 * count <= proposed.shape[1])
    elif rule == "any_visible":
        accept = valid & (count == 0)
    else:
        accept = valid
    return Decision(valid, count, accept)


def active(reader):
    filters = reader.emit
    require(
        not reader.training
        and filters.ndim == 2
        and filters.device.type == "cpu"
        and all(not x.requires_grad for x in reader.parameters()),
        "use a frozen CPU reader",
    )
    informed = filters.amax(-1) > filters.amin(-1)
    require(informed.any(), "no trained output slots")
    return informed


def veto(pair, prediction, slots, rule="majority"):
    """On rejection move all address mass to fallback. Accepted distributions stay intact."""
    x = prediction.address
    require(
        type(slots) is torch.Tensor
        and slots.device.type == "cpu"
        and slots.dtype == torch.bool
        and slots.ndim == 1
        and slots.any()
        and type(x) is torch.Tensor
        and x.device.type == "cpu"
        and x.is_floating_point()
        and x.shape == (len(pair.visible), len(slots), pair.tokens[0].numel())
        and x.isfinite().all()
        and (x >= 0).all()
        and (x.sum(-1) <= 1.000002).all()
        and not x[:, ~slots].count_nonzero()
        and not x.masked_select(~pair.valid.flatten(1)[:, None]).count_nonzero(),
        "invalid or out-of-support address mass",
    )
    ids = prediction.top(pair)[:, slots]
    outcome = decide(pair.visible, ids, rule)
    return Prediction(x * outcome.accepted[:, None, None]), outcome
