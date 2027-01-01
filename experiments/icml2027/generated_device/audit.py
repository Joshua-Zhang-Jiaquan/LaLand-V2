"""Private numeric comparisons for a disposable D2 trajectory.

Only local gradients differ by rank. Each synchronized inventory is checked on
every replica. Rank zero also checks every value against the saved reference.
"""

from math import isclose, isfinite
from pathlib import Path

import torch

from state_measure import SCALARS
from training import train
from vocab_qualify.protocol import check
from long_training import contract
from . import compare


def gradients(net, *, copy=False):
    out = {}
    for name, p in net.named_parameters():
        check(
            (p.grad is not None) == p.requires_grad, "incomplete or unexpected gradient"
        )
        if p.requires_grad:
            grad = p.grad.detach()
            check(
                grad.shape == p.shape
                and grad.dtype == p.dtype
                and grad.device == p.device,
                "gradient layout",
            )
            out[name] = (
                grad.clone(memory_format=torch.contiguous_format)
                if copy
                else grad.contiguous()
            )
    return out


def inventory(net, opt, count):
    """Use parameter order for all named values, including zero-dimensional counters."""
    check(
        type(count) is int and 0 <= count <= 2 and isinstance(opt, torch.optim.AdamW),
        "invalid AdamW or count",
    )
    weights = {f"parameter/{n}": p.detach() for n, p in net.named_parameters()}
    for n, b in net.named_buffers():
        weights[f"buffer/{n}"] = b.detach().contiguous()
    check(
        any(n.endswith(".target_basis") for n in weights),
        "missing nonpersistent target basis",
    )
    names = {p: n for n, p in net.named_parameters() if p.requires_grad}
    check(set(opt.state) == (set(names) if count else set()), "AdamW coverage")
    groups = []
    seen = []
    for g in opt.param_groups:
        members = [names[p] for p in g["params"]]
        seen.extend(members)
        groups.append(
            dict(
                members=members, settings={k: v for k, v in g.items() if k != "params"}
            )
        )
    check(
        len(groups) == 2 and sorted(seen) == sorted(names.values()),
        "wrong optimizer membership",
    )
    moments = {}
    if count:
        steps = []
        for p, n in names.items():
            record = opt.state[p]
            check(set(record) == {"exp_avg", "exp_avg_sq", "step"}, "AdamW fields")
            for key in ("exp_avg", "exp_avg_sq", "step"):
                value = record[key]
                check(
                    value.dtype == torch.float32
                    and value.shape == (() if key == "step" else p.shape),
                    "moment shape or type",
                )
                if key == "step":
                    steps.append(value)
                moments[f"{key}/{n}"] = value.detach()
        check((torch.stack(steps) == count).all().item(), "AdamW cursor")
    return (
        dict(count=count, groups=contract.digest(groups), trainable=len(names)),
        weights,
        moments,
    )


def fresh(net, opt, count):
    check(all(p.grad is None for p in net.parameters()), "restored gradients")
    meta, weights, moments = inventory(net, opt, count)
    return train.consensus(
        dict(
            **meta,
            weights=compare.fingerprint(weights),
            moments=compare.fingerprint(moments) if count else None,
        )
    )


def error(left, right):
    """Use the training scalar tolerances. FP32 tensor tolerances are separate."""
    check(
        all(
            left[k] == right[k]
            for k in ("width", "batch", "answer_count", "lr", "packed")
        ),
        "different update geometry",
    )
    fractions = {}
    for key in SCALARS:
        a, b = left[key], right[key]
        check(isfinite(a) and isfinite(b), "nonfinite loss component")
        fractions[key] = abs(a - b) / max(1e-5, 0.002 * max(abs(a), abs(b)))
    return dict(
        exact=left == right,
        passed=all(
            isclose(left[k], right[k], rel_tol=0.002, abs_tol=1e-5) for k in SCALARS
        ),
        max_abs=max(abs(left[k] - right[k]) for k in SCALARS),
        max_fraction=max(fractions.values()),
    )


def _identity(result):
    return {key: result[key] for key in ("sha256", "elements", "tensors")}


def _bounds(result):
    return {key: result[key] for key in ("passed", "exact", "max_abs", "max_fraction")}


def merge(items):
    check(items, "missing paired errors")
    return dict(
        exact=all(r["exact"] for r in items),
        passed=all(r["passed"] for r in items),
        max_abs=max(r["max_abs"] for r in items),
        max_fraction=max(r["max_fraction"] for r in items),
    )


class Witnesses:
    """One private scratch directory and one in-memory pin map per worker."""

    def __init__(self, directory, rank):
        self.directory = Path(directory)
        self.rank = rank
        self.pins = {}

    def _check(self, key, values, store, prior):
        info = None
        bounds = {}
        if key == "local" or self.rank == 0:
            for tag in prior:
                path, expected = self.pins[tag, key]
                result = compare.compare(path, values, expected=expected)
                check(
                    info is None or info == _identity(result),
                    "snapshot changed between comparisons",
                )
                info = _identity(result)
                bounds[tag] = _bounds(result)
            if store:
                check((store, key) not in self.pins, "witness would be overwritten")
                # If the candidate is byte identical, reuse the native witness for the restart.
                if prior and bounds[prior[0]]["exact"]:
                    self.pins[store, key] = self.pins[prior[0], key]
                else:
                    path = self.directory / f"{store}-{key}"
                    saved = compare.save(path, values)
                    check(
                        info is None or info == saved, "snapshot changed while saving"
                    )
                    info = saved
                    self.pins[store, key] = path, saved["sha256"]
        return info if info is not None else compare.fingerprint(values), bounds

    def observe(self, net, opt, count, snapshots, *, store, prior):
        check(
            len(snapshots) == 2
            and (store, prior)
            in (
                ("n1", ()),
                ("n2", ()),
                (None, ("n2",)),
                (None, ("n1",)),
                ("c2", ("n2",)),
                (None, ("n2", "c2")),
            ),
            "unregistered comparison",
        )
        result = failure = None
        try:
            meta, weights, moments = inventory(net, opt, count)
            info = {}
            checks = {}
            for key, values in (
                ("local", snapshots[0]),
                ("preclip", snapshots[1]),
                ("clipped", gradients(net)),
                ("weights", weights),
                ("moments", moments),
            ):
                info[key], checks[key] = self._check(key, values, store, prior)
            local = info.pop("local")
            result = meta, info, checks, local
        except Exception as exc:
            failure = type(exc).__name__
        failures = train.gather(failure)
        check(not any(failures), f"local numeric witness failures {failures}")
        meta, info, checks, local = result
        common = train.consensus(dict(**meta, **info))
        replicas = train.gather(dict(local=local, bounds=checks))
        check(
            len({r["local"]["sha256"] for r in replicas}) == len(replicas),
            "identical local first-row gradients",
        )
        bounds = {}
        for tag in prior:
            parts = [r["bounds"]["local"][tag] for r in replicas]
            parts.extend(replicas[0]["bounds"][k][tag] for k in info)
            bounds[tag] = merge(parts)
        return common, [r["local"] for r in replicas], bounds
