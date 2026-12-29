"""A positive background built only from retained pages, in FP32 even under CPU autocast."""

import torch
import model


def _group(spec, pack, fields, projected):
    """All local ranges have the same length and number of retained pages in this group."""
    k, v = fields[:2]
    m = len(pack.ids)
    width = len(pack.visible) // m
    h, d = spec.heads, spec.width
    decay = weight = None
    if spec.forget:
        gate = fields[2].index_select(0, torch.tensor(pack.visible, dtype=torch.long))
        f = gate.view(m, width, h, 2 * d, 1)
        # Exclusive suffix products retain the forget factor of every removed write.
        products = f.flip(1).cumprod(1).flip(1)
        decay = products[:, 0]
        suffix = torch.cat((products[:, 1:], torch.ones_like(f[:, :1])), 1)
        chosen = torch.tensor(pack.selected, dtype=torch.long)
        weight = suffix.flatten(0, 1).index_select(0, chosen)
    if not pack.retained:
        return torch.zeros((m, h, 2 * d, d + 1), dtype=torch.float32), decay
    index = torch.tensor(pack.retained, dtype=torch.long)
    if spec.write:
        w = fields[-1].index_select(0, index)
        weight = w if weight is None else w * weight
    if pack.projected:
        # Select the contracted pages explicitly. No zero times a future page.
        mats = projected.index_select(0, torch.tensor(pack.projected, dtype=torch.long))
        if weight is not None:
            mats = mats * weight
        state = mats.reshape(m, -1, h, 2 * d, d + 1).sum(dim=1)
    else:
        features = model.phi(k.index_select(0, index))
        if weight is not None:
            features = features * weight.transpose(-1, -2)
        values = model.append_one(v.index_select(0, index))
        features = features.view(m, -1, h, 16, 2 * d).transpose(1, 2).flatten(2, 3)
        values = values.view(m, -1, h, 16, d + 1).transpose(1, 2).flatten(2, 3)
        state = features.transpose(-1, -2) @ values
    return state, decay


def _local(spec, layout, inputs):
    fields = tuple(torch.cat(inputs[i :: spec.columns], dim=0) for i in range(spec.columns))
    projected = None
    if layout.pages:
        index = torch.tensor(layout.pages, dtype=torch.long)
        projected = model.state_of(
            fields[0].index_select(0, index), fields[1].index_select(0, index)
        )
    table = [None] * layout.work["unique_locals"]
    for pack in layout.groups:
        states, decay = _group(spec, pack, fields, projected)
        decays = decay.unbind(0) if decay is not None else [None] * len(pack.ids)
        for idx, x, f in zip(pack.ids, states.unbind(0), decays, strict=True):
            table[idx] = (x, f)
    return table


def execute(tape, inputs):
    spec = tape.spec
    stride = 1 + int(spec.forget)
    split = tape.summaries * stride
    with torch.autocast("cpu", enabled=False):
        nodes = [
            (inputs[i], inputs[i + 1] if spec.forget else None) for i in range(0, split, stride)
        ]
        locals_ = _local(spec, tape.layout, inputs[split:]) if tape.layout.groups else []
        states = []
        for path in tape.paths:
            if not path:
                states.append(
                    torch.zeros((spec.heads, 2 * spec.width, spec.width + 1), dtype=torch.float32)
                )
                continue
            s = None
            for code in path:
                x, f = nodes[~code] if code < 0 else locals_[code]
                if s is None:
                    s = x
                elif f is not None:
                    s = torch.addcmul(x, s, f)
                else:
                    s = s + x
            states.append(s)
        return torch.stack(states)
