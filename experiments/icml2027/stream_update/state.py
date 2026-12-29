"""Full typed byte fingerprints at untimed boundaries of a generated training probe."""

from hashlib import sha256
import torch
from data import check
from long_training import contract as c


def fingerprint(named, chunk=1 << 20):
    """Move bounded slices to CPU and encode tensor boundaries independent of chunk size."""
    check(type(chunk) is int and chunk > 0 and named, "empty state")
    hasher = sha256()
    for name, value in sorted(named.items()):
        check(
            type(name) is str and isinstance(value, torch.Tensor) and value.layout == torch.strided,
            "expected dense tensor inventory",
        )
        header = c.canonical([name, str(value.dtype), list(value.shape)])
        hasher.update(len(header).to_bytes(8, "big"))
        hasher.update(header)
        for part in value.detach().flatten().split(chunk):
            cpu = part.to("cpu").contiguous()
            check(bool(torch.isfinite(cpu).all()), "nonfinite state tensor")
            hasher.update(cpu.view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


@torch.no_grad()
def state(model, opt, step, gradients):
    check(type(step) is int and step >= 0 and type(gradients) is bool, "invalid update")
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    check(
        trainable
        and all(
            (p.grad is not None) == (p.requires_grad and gradients) for p in model.parameters()
        ),
        "gradient coverage",
    )
    check(set(opt.state) == (set(trainable.values()) if step > 0 else set()), "AdamW coverage")
    names = {p: n for n, p in trainable.items()}
    groups = []
    seen = []
    for g in opt.param_groups:
        members = [names[p] for p in g["params"]]
        groups.append(dict(members=members, settings={k: v for k, v in g.items() if k != "params"}))
        seen.extend(members)
    check(sorted(seen) == sorted(trainable), "missing or repeated optimizer parameter")
    tensors = {}
    for p, record in opt.state.items():
        check(
            set(record) == {"step", "exp_avg", "exp_avg_sq"}
            and record["step"].shape == ()
            and float(record["step"]) == step,
            "optimizer cursor",
        )
        for k, v in record.items():
            if k != "step":
                check(
                    v.shape == p.shape and v.dtype == p.dtype == torch.float32,
                    "moment dtype or shape",
                )
            tensors[names[p] + "." + k] = v
    grads = {k: v.grad for k, v in trainable.items()} if gradients else {}
    check(
        all(v.shape == trainable[k].shape and v.dtype == torch.float32 for k, v in grads.items()),
        "wrong gradient layout",
    )
    return dict(
        step=step,
        parameter_tensors=len(trainable),
        model=fingerprint(model.state_dict()),
        groups=c.digest(groups),
        moments=fingerprint(tensors) if tensors else None,
        gradients=fingerprint(grads) if grads else None,
    )
