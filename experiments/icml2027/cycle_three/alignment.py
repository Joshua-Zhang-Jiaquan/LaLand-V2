"""Relative token alignments inside an immutable pair of retrieved pages."""

import torch
from torch import nn
from torch.nn import functional as F

import model as block
from architecture.copy_read import Terms
from cycle_two.model import EvidenceHead


def matches(recent, current, ids, valid):
    """Return two [batch, blocks, destination, page, source] integer features.

    suffix[t,j] is the number of identical tokens immediately preceding t and j.
    anchor[t,j] is the longest match ending at j whose other end is among the
    last page_size tokens strictly before t. Neither feature crosses source pages.
    """
    width = recent.size(-1)
    source = ids.unflatten(-1, (2, width))
    # The first prediction sees just the latest complete page. Subsequent rows
    # see a growing prefix of the same decoder buffer that was used for logits.
    visible = torch.cat((recent, current[..., :-1]), dim=-1)
    equal = visible[..., None, None] == source.unsqueeze(2)
    run = (equal & valid.view_as(source).unsqueeze(2)).to(torch.uint8)
    # Double the known diagonal length each pass. For 16 slots this is four
    # shifts rather than a chain of 16 serial transitions or all n-gram windows.
    stride = 1
    while stride < width:
        earlier = F.pad(run[..., :-stride, :, :-stride], (stride, 0, 0, 0, stride, 0))
        run = run + (run == stride) * earlier
        stride *= 2
    suffix = F.pad(run[..., width - 1 :, :, :-1], (1, 0))
    anchor = run.unfold(2, width, 1).amax(-1)
    return suffix, anchor


class AlignedHead(EvidenceHead):
    """Use suffix agreement and context-dependent relative offsets as copy evidence."""

    def __init__(self, c):
        super().__init__(c)
        self.width = c.page_size
        self.shift = nn.Linear(c.d_model, 2 * self.width - 1 + 2)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)
        # Preserve the inherited probability of copying until the decoder has
        # learned when a repeated span actually predicts the next token.
        self.reliability = nn.Linear(c.d_model, 1)
        nn.init.zeros_(self.reliability.weight)
        nn.init.zeros_(self.reliability.bias)

    def adjustment(self, h, recent, current, read):
        suffix, anchor = matches(recent, current, read.ids, read.valid)
        raw = self.shift(h).float()
        with block.fp32(h):
            # Center at the uniform kernel, so initialization contributes no
            # preference for any learned signed offset. The direct channel is
            # a generic prior for continuing repeated contiguous token spans.
            offsets = raw[..., :-2].softmax(-1) - 1.0 / (2 * self.width - 1)
            kernel = offsets.unfold(-1, self.width, 1).flip(-2)
            direct, relative = (2 * raw[..., -2:].sigmoid()).unbind(-1)
            prior = torch.log1p(suffix.float().pow(4))
            transfer = torch.log1p(anchor.float().pow(4)) @ kernel
            logits = direct[..., None, None] * prior + relative[..., None, None] * transfer
            return logits.flatten(-2)

    def terms(self, h, read):
        d = self.q.in_features
        base = super().terms(h[..., :d], read)
        if h.size(-1) == d:
            return base
        # Rank addresses by agreement. Learn separately whether that evidence
        # warrants increasing or decreasing the total probability of copying.
        trust = torch.tanh(self.reliability(h[..., :d]).float()).squeeze(-1)
        with block.fp32(h):
            scores = base.pointer + h[..., d:].float()
            change = scores.logsumexp(-1)
            copy = base.log_copy + trust * change
            total = torch.logaddexp(base.log_keep, copy)
            return Terms(scores - change[..., None], base.log_keep - total, copy - total)
