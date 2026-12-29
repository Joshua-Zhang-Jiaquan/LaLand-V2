"""Synthetic differentiable page reads. No language model, optimizer or dataset."""

import torch
from architecture.archive import Pages
from architecture.network import stream_checkpoint
from long_audit.sparse_trial import GroupedPages, SparsePages

ARCHIVES = {"original": Pages, "sparse": SparsePages, "grouped": GroupedPages}


def mismatches(x, y):
    # Include sign-of-zero disagreements in strict bitwise reporting.
    integer = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    return (x.view(integer) != y.view(integer)).sum()


def difference(observed, reference):
    """Compare every tensor element, reducing on device before scalar conversion."""
    counts = []
    sums = []
    maxima = []
    for x, y in zip(observed, reference, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("comparison shape")
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = x.to(dtype) - y.to(dtype)
        counts.append(mismatches(x, y))
        sums.append(torch.stack((delta.square().sum(), y.to(dtype).square().sum())))
        maxima.append(delta.abs().max())
    mismatch = torch.stack(counts).sum()
    num, den = torch.stack(sums).sum(0)
    absolute = torch.stack(maxima).max()
    rel = (num / den.clamp_min(1e-24)).sqrt()
    if not (torch.isfinite(absolute) & torch.isfinite(rel)).item():
        raise FloatingPointError("nonfinite comparison")
    return int(mismatch.item()), float(absolute.item()), float(rel.item())


class Work:
    def __init__(self, c, seed, device):
        self.case = c
        self.device = device
        g = torch.Generator(device=device).manual_seed(seed)

        def sample(*size):
            return torch.randn(size, dtype=torch.bfloat16, device=device, generator=g)

        self.indices = []
        self.inputs = []
        self.upstream = []

        def append(width):
            self.inputs.extend(
                sample(c.batch, width // 16, c.heads, 16, c.dim).requires_grad_(True)
                for _ in range(2)
            )

        if c.prior:
            append(c.prior)
        b = c.segment // 32
        for start in range(c.prior, c.width, c.segment):
            append(c.segment)
            p = (torch.arange(b, device=device)[None, :, None] * 2 + start // 16).expand(
                c.batch, -1, 1
            )
            # A query reads recency plus two strictly older pages, with replacement.
            u = torch.rand((c.batch, b, 2), device=device, generator=g)
            selected = (u * (p - 1).clamp_min(1)).long().masked_fill(p < 2, -1)
            if c.pattern == "repeat":
                selected = selected.clamp_max(0)
            keys = torch.cat((p - 1, selected), -1)
            if c.pattern == "empty":
                keys.fill_(-1)
            self.indices.append(keys)
            self.upstream.extend(sample(c.batch, b, 3, c.heads, 16, c.dim) for _ in range(2))

    def forward(self, method):
        c = self.case
        cls = ARCHIVES[method]
        if c.prior:
            init = tuple(Pages((v,)) for v in self.inputs[:2])
            active = self.inputs[2:]
        else:
            init = (None, None)
            active = self.inputs

        def piece(a, b, k, v, ids):
            a = cls.append(a, k)
            b = cls.append(b, v)
            return a, b, a.fetch(ids), b.fetch(ids)

        def group(lo, hi, state):
            result = []
            a, b = state
            for i in range(lo, hi):
                args = (a, b, active[2 * i], active[2 * i + 1], self.indices[i])
                a, b, rk, rv = stream_checkpoint(piece, *args) if c.checkpoint else piece(*args)
                result.extend([rk, rv])
            return (a, b), tuple(result)

        outputs = []
        state = init
        for start in range(0, c.cuts, 16):
            args = (start, min(c.cuts, start + 16), state)
            state, part = (
                stream_checkpoint(group, *args) if c.checkpoint and c.cuts > 16 else group(*args)
            )
            outputs.extend(part)
        return tuple(outputs)

    def backward(self, outputs):
        return torch.autograd.grad(outputs, self.inputs, grad_outputs=self.upstream)

    def pair(self, method):
        outputs = self.forward(method)
        return outputs, self.backward(outputs)

    @torch.no_grad()
    def independent(self, outputs, grads):
        """Check two independent payload coordinates in FP64 on the host.

        This reference uses a contiguous page table and direct index_add. It has
        no archive calls, sparse representation, merge logic or replay machinery.
        """
        c = self.case
        idx = torch.cat(self.indices, 1).cpu()
        positions = (c.prior // 16 + 2 * torch.arange(idx.size(1)))[None, :, None]
        invalid = (idx < -1) | (idx >= positions)
        bad = int(invalid.sum()) + int(
            ((idx[..., 1:] >= 0) & (idx[..., 1:] >= positions - 1)).sum()
        )
        if c.pattern == "empty":
            bad += int((idx != -1).sum())
        else:
            bad += int((idx[..., :1] != positions - 1).sum())
        if bad:
            raise ValueError("noncausal synthetic visit")

        def payload(tensors, side):
            compact = [
                torch.stack((t[..., 0, 0, 0], t[..., -1, -1, -1]), -1) for t in tensors[side::2]
            ]
            return torch.cat(compact, 1).cpu().double()

        actual = []
        expected = []
        mismatches = 0
        for side in range(2):
            table = payload(self.inputs, side)
            dy = payload(self.upstream, side)
            reads = payload(outputs, side)
            dx = payload(grads, side)
            ref = torch.zeros_like(table)
            for b, ids in enumerate(idx):
                valid = ids >= 0
                want = table[b, ids.clamp_min(0)].masked_fill(~valid[..., None], 0)
                mismatches += int((reads[b] != want).sum())
                ref[b].index_add_(0, ids[valid], dy[b][valid])
            actual.append(dx)
            expected.append(ref)
        _, maximum, rel = difference(actual, expected)
        return mismatches, bad, maximum, rel

    def validate(self, method):
        ref, base = self.pair("original")
        y, grad = self.pair(method)
        with torch.no_grad():
            f, _, _ = difference(y, ref)
            g, maximum, relative = difference(grad, base)
            misses, bad, error, rel = self.independent(y, grad)
            return dict(
                sum_output_values=sum(v.numel() for v in y),
                sum_gradient_values=sum(v.numel() for v in grad),
                sum_forward_diff=f,
                sum_gradient_diff=g,
                sum_reference_forward_diff=misses,
                sum_invalid_reads=bad,
                max_gradient_abs=maximum,
                max_gradient_rel_l2=relative,
                max_reference_grad_abs=error,
                max_reference_grad_rel_l2=rel,
            )
