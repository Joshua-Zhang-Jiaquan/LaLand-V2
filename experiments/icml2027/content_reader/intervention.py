"""Optional paired scoring on an unmodified, copy-enabled block model."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def score_slots(model, h, bank, selection, address):
    """Keep original logits and copy gates, replacing informative pointers only."""
    if model.training:
        raise ValueError("use an eval-mode model")
    if len(bank) == 5 or address is None:
        return model.score_slots(h, bank, selection)
    if type(selection) is int:
        selection = (slice(None), slice(None), selection)
    read = bank[5]
    if (
        address.ids.shape != read.ids.shape
        or address.valid.shape != read.valid.shape
        or not torch.equal(address.ids, read.ids)
        or not torch.equal(address.valid, read.valid)
    ):
        raise ValueError("bind the reader to the same prepared block bank")
    logits = model.logits(h[selection])
    terms = model.copy_head.terms(h, read)
    with torch.autocast(h.device.type, enabled=False):
        base = F.log_softmax(logits.float(), -1) + terms.log_keep[selection][..., None]
        pointer = torch.where(address.informative[..., None], address.log_pointer, terms.pointer)
        indices = read.ids.unsqueeze(-2).expand_as(pointer)[selection]
        support = read.valid.unsqueeze(-2).expand_as(pointer)[selection]
        # Match the checkpoint's duplicate-ID policy exactly. The address
        # changes only the conditional pointer scores, never the learned gate.
        same = (indices.unsqueeze(-1) == indices.unsqueeze(-2)) & support.unsqueeze(-2)
        grouped = torch.logsumexp(pointer[selection].unsqueeze(-2).masked_fill(~same, -1e30), -1)
        leader = support & ~same.tril(-1).any(-1)
        old = base.gather(-1, indices)
        updated = torch.logaddexp(old, terms.log_copy[selection][..., None] + grouped)
        return base.scatter_add(-1, indices, torch.where(leader, updated - old, 0.0))


class _Prediction:
    """A per-call facade that shares immutable checkpoint weights and carry."""

    def __init__(self, model, reader, state, shuffle):
        self.model = model
        self.reader = reader
        self.state = state
        self.shuffle = shuffle
        self.address = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def prepare(self, *args, **kwargs):
        result = self.model.prepare(*args, **kwargs)
        if kwargs.get("read_only") and self.state is not None and len(result[1]) == 6:
            # The latest complete page is already present in the raw ID archive.
            # Value shuffle uses the original addressing and perturbs values only.
            read = result[1][5]
            visible = self.state.copy_ids.chunks[-1][:, -1:].to(read.ids.device)
            selected = (
                self.state.copy_ids.fetch(result[2]).long()
                if self.shuffle
                else read.ids.unflatten(-1, (2, 16))
            )
            self.address = self.reader(visible, selected, read.valid.unflatten(-1, (2, 16)))
            if self.shuffle:
                self.address = self.address._replace(ids=read.ids)
        return result

    def score_slots(self, h, bank, selection, *, copy=True):
        if not copy:
            return self.model.score_slots(h, bank, selection, copy=False)
        return score_slots(self.model, h, bank, selection, self.address)


@torch.no_grad()
def predict(
    model,
    reader,
    state,
    *,
    greedy=True,
    seed=42,
    generate=True,
    diagnostics=None,
    prefix=None,
    return_state=False,
):
    """Mirror the block predictor. Use only on an existing copy-enabled checkpoint.

    The intervention performs one lookup through the model, reusing the same
    two pages through all reveals. Without a checkpoint gate use from_prefix
    for standalone conditional address measurements.
    """
    if model.training or getattr(model, "copy_head", None) is None:
        raise ValueError("a paired mixture intervention requires an eval-mode copy checkpoint")
    if state is not None and getattr(state, "copy_ids", None) is None:
        raise ValueError("prefill with the same copy-enabled model")
    if reader.kernel.device != model.bos.device:
        raise ValueError("move the reader to the checkpoint device")
    shuffle = bool(diagnostics and diagnostics.get("shuffle"))
    view = _Prediction(model, reader, state, shuffle)
    return type(model).predict(
        view,
        state,
        greedy=greedy,
        seed=seed,
        generate=generate,
        diagnostics=diagnostics,
        prefix=prefix,
        return_state=return_state,
    )
