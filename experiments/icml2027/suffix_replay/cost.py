"""Shape-only logical storage, memory access and operation envelopes."""

from collections import Counter
import json

import torch
from torch.utils._pytree import tree_leaves
from torch.utils._python_dispatch import TorchDispatchMode

from .suffix import apply, Carry


def tensors(value):
    return [v for v in tree_leaves(value) if torch.is_tensor(v)]


def logical(items):
    return sum(t.numel() * t.element_size() for t in items)


VIEWS = {
    "view",
    "_unsafe_view",
    "alias",
    "detach",
    "slice",
    "select",
    "transpose",
    "unsqueeze",
    "squeeze",
    "permute",
    "expand",
    "as_strided",
    "reshape",
    "movedim",
    "t",
    "unflatten",
    "split",
    "split_with_sizes",
}
POINTWISE = {"where", "eq", "ne", "lt", "le", "ge", "gt", "bitwise_and", "add", "mul", "sub"}


class Cost(TorchDispatchMode):
    """Count logical tensor accesses. A view changes metadata only."""

    def __init__(self):
        self.stats = Counter()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        name = func._schema.name.split("::")[-1]
        self.ops[name] += 1
        if name in VIEWS:
            return result
        inputs, outputs = tensors((args, kwargs)), tensors(result)
        read, write = logical(inputs), logical(outputs)
        out_n = sum(x.numel() for x in outputs)
        if name in POINTWISE:
            read = sum(max(x.numel(), out_n) * x.element_size() for x in inputs)
            metric = (
                "matrix_fp_ops"
                if name in ("add", "mul")
                else ("element_selects" if name == "where" else "mask_ops")
            )
            self.stats[metric] += out_n
        elif name in ("slice_backward", "select_backward"):
            # Zero the destination and copy in the selected gradient.
            write += read
        elif name == "sum":
            self.stats["matrix_fp_ops"] += inputs[0].numel()
        elif name in ("all", "any"):
            self.stats["mask_ops"] += inputs[0].numel()
        elif name not in {
            "clone",
            "cat",
            "scalar_tensor",
            "empty",
            "empty_strided",
            "zeros",
            "new_zeros",
            "copy_",
            "fill_",
            "full",
            "new_empty",
            "zero_",
            "zeros_like",
        }:
            raise RuntimeError(f"add accounting rule for {name}")
        self.stats["read_upper"] += read
        self.stats["write_upper"] += write
        self.stats["allocated_output_upper"] += logical(outputs)
        return result

    def report(self):
        for key in ("matrix_fp_ops", "element_selects", "mask_ops"):
            self.stats.setdefault(key, 0)
        return dict(
            **self.stats,
            access_upper=self.stats["read_upper"] + self.stats["write_upper"],
            ops=dict(self.ops),
        )


def count(heads=2, dim=64, pages=256, width=3, gated=False, device="meta", batch=1):
    if device not in ("meta", "cpu") or pages < 2 or pages % 2:
        raise ValueError("CPU and shape-only probes require paired pages")
    n = pages // 2

    def leaf(p, decay=False):
        return torch.ones(
            (batch, p, heads, 2 * dim, 1 if decay else dim + 1),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )

    native, full, old = (leaf(n) for i in range(3))
    per = leaf(pages)
    f, w = (leaf(pages, True), leaf(pages, True)) if gated else (None, None)
    previous = Carry(
        leaf(1 if width == 3 else width // 2),
        None if width == 3 else leaf(width),
        leaf(2 if width == 3 else width, True) if gated else None,
    )
    pos = torch.arange(0, pages, 2, device=device)
    ids = torch.stack((pos - 2, pos - 3), -1).clamp_min(-1)[None].expand(batch, -1, -1).clone()
    saved = []

    def pack(x):
        saved.append(x.untyped_storage().nbytes())
        return x

    operands = (native, full, old, per, f, w, ids, pos, previous, width)
    fw, bw = Cost(), Cost()
    with fw, torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        state, carry, _ = apply(*operands)
    outputs = tensors((state, carry))
    grad = [torch.ones_like(x) for x in outputs]
    with bw:
        torch.autograd.grad(
            outputs,
            [x for x in tensors(operands) if x.requires_grad],
            grad_outputs=grad,
            allow_unused=True,
        )
    incoming = logical(grad)
    saved_bytes = sum(saved)
    out_bytes = logical(tensors(carry))
    # The native graph may already have gradient edges to the scan
    # boundary, page writes and gate factors. Charge one additional
    # FP32 accumulation per shared input of this isolated subgraph.
    matrix = batch * heads * 2 * dim * (dim + 1)
    scalar = batch * heads * 2 * dim
    joins = n * matrix
    if gated:
        joins += pages * scalar
    if width != 3:
        joins += pages * matrix
        if gated:
            joins += pages * scalar
    join_alloc = 4 * joins
    join_traffic = 3 * join_alloc
    return dict(
        batch=batch,
        pages=pages,
        width=width,
        heads=heads,
        dim=dim,
        gated=gated,
        gradient_join_fp_ops_upper=joins,
        gradient_join_access_upper=join_traffic,
        gradient_join_alloc_upper=join_alloc,
        persistent_carry_bytes=out_bytes,
        forward=fw.report(),
        backward=bw.report(),
        incoming_gradient_bytes=incoming,
        saved_storage_upper=saved_bytes,
        backward_payload_upper=saved_bytes
        + incoming
        + bw.stats["allocated_output_upper"]
        + join_alloc,
        nested_3f_1b_traffic_upper=3 * fw.report()["access_upper"]
        + bw.report()["access_upper"]
        + join_traffic,
        nested_3f_1b_no_reuse_upper=3 * fw.stats["allocated_output_upper"]
        + saved_bytes
        + incoming
        + bw.stats["allocated_output_upper"]
        + join_alloc,
    )


def report():
    return dict(
        source="PyTorch shape-only dispatch",
        scope="incremental steady cut, tensor payload under single-touch accounting. No measured device traffic.",
        width_cases=[
            count(heads=h, width=w, gated=g)
            for h in (2, 4)
            for w in (3, 4, 16, 64)
            for g in (False, True)
        ],
        packed_shape_upper=count(batch=4, heads=2, width=3, pages=1024),
        torch_version=str(torch.__version__),
        training_authorized=False,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, allow_nan=False, sort_keys=True))
