"""Generated CPU inference reference for alternate ordered historical pages."""

import math

import torch

from architecture.archive import Pages
from cycle_four.reader import ResidualReader
from cycle_three.model import Address
from cycle_two.reader import rms
from donor_65.members import require


def _gather(archive, rows, pages):
    """Read every requested (batch, page) exactly once per occurrence, across chunks."""
    chunks = archive.chunks
    result = chunks[0].new_empty((*pages.shape, *chunks[0].shape[2:]))
    start = 0
    for chunk in chunks:
        stop = start + chunk.size(1)
        i, j = ((pages >= start) & (pages < stop)).nonzero(as_tuple=True)
        if i.numel():
            result[i, j] = chunk[rows[i], pages[i, j] - start]
        start = stop
    return result


def _bias(net, values, queries, gates, index):
    """Reuse native query vectors and gate logits from both reads, when present."""
    c = net.cfg

    def heads(x):
        return x.unflatten(-1, (c.kv_heads, c.dh)).transpose(1, 2)

    keys = rms(heads(net.refiner.key(values)))

    def score(query):
        att = (rms(heads(query[index])) @ keys.transpose(-1, -2)) / math.sqrt(c.dh)
        return att.sum(1)

    with torch.autocast("cpu", enabled=False):
        first = score(queries[0])
        weight = gates[0][index].float().sigmoid().chunk(3, -1)[2]
        bias = weight * first / math.sqrt(c.kv_heads)
        if c.rounds == 2:
            delta = (gates[1][index].float() + c.correction_logit).sigmoid().chunk(3, -1)[2]
            bias = bias + delta * (score(queries[1]) - first) / math.sqrt(c.kv_heads)
    return bias


def rebuild(net, carry, primary_pages, alternate_pages, primary, streams, *, positions):
    """Replace only redirected blocks of an authenticated full F1 or F2 Address.

    positions gives absolute query-start page indices [N] or [B,N] before selection.
    Call in the same CPU inference and autocast context as the original read.
    """
    c = net.cfg
    queries, gates = streams
    require(
        not net.training
        and not torch.is_grad_enabled()
        and torch.get_num_threads() == 1
        and net.bos.device.type == "cpu"
        and not c.hierarchy
        and c.alignment
        and c.rounds in (1, 2)
        and (c.rounds == 1 or isinstance(net.refiner, ResidualReader))
        and c.block_size == 32
        and c.page_size == 16
        and len(queries) == len(gates) == c.rounds,
        "expected single-threaded inference with a complete flat reader trace",
    )
    require(
        isinstance(primary, Address)
        and all(
            isinstance(t, torch.Tensor) and t.device.type == "cpu"
            for t in (primary_pages, alternate_pages, positions, *primary, *queries, *gates)
        )
        and primary_pages.dtype == alternate_pages.dtype == positions.dtype == torch.long
        and primary_pages.ndim == 3
        and primary_pages.shape == alternate_pages.shape
        and primary_pages.size(-1) == 2,
        "expected matching CPU page pairs and positions",
    )
    b, n, _ = primary_pages.shape
    h = c.kv_heads * c.dh
    require(
        min(b, n) > 0
        and positions.shape in ((n,), (b, n))
        and all(x.shape == (b, n, 32, h) for x in queries)
        and all(x.shape == (b, n, 32, 3) for x in gates)
        and primary.ids.shape == primary.valid.shape == (b, n, 32)
        and primary.keys.shape == (b, n, 32, c.copy_dim)
        and primary.bias.shape == (b, n, 32, 32)
        and primary.recent.shape == (b, n, 16)
        and primary.valid.dtype == torch.bool
        and primary.valid.all(),
        "inconsistent trace, address or valid mask",
    )
    for archive, dims in ((carry.values, (c.kv_heads, 16, c.dh)), (carry.copy_ids, (16,))):
        require(
            isinstance(archive, Pages)
            and archive.start == 0
            and archive.chunks
            and all(
                x.device.type == "cpu" and x.size(0) == b and x.shape[2:] == dims
                for x in archive.chunks
            ),
            "expected complete CPU page archives",
        )
    end = carry.values.size(1)
    pos = positions.expand(b, n)
    require(
        end == carry.copy_ids.size(1)
        and end % 2 == 0
        and torch.equal(pos, (end - 2 * n + 2 * torch.arange(n)).expand(b, n)),
        "absolute positions must describe the original suffix",
    )
    for pair in (primary_pages, alternate_pages):
        require(
            ((pair >= 0) & (pair < pos[..., None] - 1)).all()
            and (pair[..., 0] != pair[..., 1]).all(),
            "noncausal or incomplete historical pair",
        )

    index = (primary_pages != alternate_pages).any(-1).nonzero(as_tuple=True)
    if not index[0].numel():
        return primary

    pages = alternate_pages[index]
    ids = _gather(carry.copy_ids, index[0], pages).flatten(1).long()
    values = _gather(carry.values, index[0], pages)
    # [M,2,H,16,D] to [M,32,H*D]. Both key projections act per token.
    values = values.transpose(2, 3).reshape(len(ids), 32, h)
    keys = net.copy_head.k(values).float() + net.copy_head.source.float()
    bias = _bias(net, values, queries, gates, index)

    def replace(current, updates):
        result = current.clone()
        result[index] = updates
        return result

    return Address(
        replace(primary.ids, ids),
        replace(primary.keys, keys),
        primary.valid,
        replace(primary.bias, bias),
        primary.recent,
    )
