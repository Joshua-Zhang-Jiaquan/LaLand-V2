"""Single-thread synthetic comparison with FP64 positive omission, without acceptance limits.

Check exact lanes at every read. Measure errors and first derivatives only at the last
read, with the same mean-state, random-state and random-mixed probes as positive_scan.
Both widened scan paths expose FP32 states to the unchanged FP32 mixed consumer.
"""

from hashlib import sha256
import json
import math
import os
from pathlib import Path

import torch

import model
from numerics.exclusion import feature, replay
from positive_online import audit as original
from positive_scan import audit as prior
from .reader import readout

INPUT = "8e27ff933ae6c13e9044e07c13956707089bfc8318dbf855528288e773d5279d"


def _cuts(p, chosen, paired):
    width = 2 if paired else p + 2
    for start in range(0, p + 2, width):
        stop = start + width
        pos = torch.arange(start, stop, 2)
        ids = torch.full((1, len(pos), 2), -1, dtype=torch.long)
        if stop == p + 2:
            ids[0, -1] = torch.tensor(chosen)
        yield start, stop, pos, ids


@torch.no_grad()
def _check(bank, k, v, p, chosen):
    """Derive the expected lanes independently of the reader and the cut representation."""
    state, rk, rv, valid, count = bank
    pos = torch.arange(0, p + 2, 2)
    ids = torch.full((len(pos), 3), -1, dtype=torch.long)
    ids[:, 0] = pos - 1
    ids[-1, 1:] = torch.tensor(chosen)
    mask = (ids[None] >= 0).repeat_interleave(16, -1)
    background = pos[None] * 16 - mask.sum(-1)
    if valid.dtype != mask.dtype or not torch.equal(valid, mask):
        raise ValueError("exact mask changed")
    if count.dtype != background.dtype or not torch.equal(count, background):
        raise ValueError("background count changed")
    for raw, got in ((k, rk), (v, rv)):
        want = raw[:, ids.clamp_min(0)].transpose(2, 3).flatten(3, 4)
        want = want.masked_fill(~mask[:, :, None, :, None], 0)
        if got.dtype != want.dtype or not torch.equal(got, want):
            raise ValueError("exact lanes changed")
    if state.shape != (1, len(pos), 1, 128, 65) or state.dtype != torch.float32:
        raise ValueError("expected FP32 state at each boundary")
    if not torch.isfinite(state).all() or state[:, 0].count_nonzero():
        raise ValueError("nonfinite state or nonzero empty prefix")


def _condition(spec, truth):
    """Old mass (recency already omitted) divided by retained mass, both positive FP64."""
    case, policy, seed = spec
    p, _, k, v, q, f, w, *_ = prior._sample(case, seed)
    f = f if "forget" in prior.GATES[policy] else torch.ones_like(f)
    w = w if "write" in prior.GATES[policy] else torch.ones_like(w)
    old = replay(k, v, f, w, p, [], torch.float64)[..., -1:]
    old_query = (feature(q.double().view(1, 1, 1, -1, 64)) @ old)[..., 0]
    retained = truth["state"][..., -1]
    if not (retained > 0).all() or not (truth["mass"] > 0).all():
        raise ValueError("missing positive FP64 denominator")
    return dict(
        feature=float((old[..., 0] / retained).max()),
        query=float((old_query / truth["mass"]).max()),
    )


def _abs(x, y):
    return float((x.double() - y).abs().max())


def _metrics(data, truth, excluded):
    """Keep the established combined metrics and expose scale, sign and operand effects."""
    stats = prior._compare(data, truth)
    x, y = data["state"], truth["state"]
    delta = (x[..., -1].double() - y[..., -1]).abs()
    sg = data["state_grad"]
    ref = truth["state_grad"]
    sizes = [grad.numel() for grad in ref.values()] + [truth["mixed"].numel()]

    def split(name, labels, widths):
        pairs = zip(data[name].split(widths), truth[name].split(widths), strict=True)
        return dict(zip(labels, pairs, strict=True))

    standard = split("standard", ("k", "v"), sizes[:2])
    mixed = split("mixed_grad", (*ref, "q"), sizes)
    stats.update(
        mass_max_abs=_abs(data["mass"], truth["mass"]),
        feature_mass_max_abs=float(delta.max()),
        feature_mass_max_rel=float((delta / y[..., -1]).max()),
        signed_state_max_abs=_abs(x[..., :-1], y[..., :-1]),
        signed_state_l2=prior._relative(x[..., :-1], y[..., :-1]),
        kv_grad_max_abs={key: _abs(*pair) for key, pair in standard.items()},
        kv_grad_l2_by_input={key: prior._relative(*pair) for key, pair in standard.items()},
        state_grad_max_abs={key: _abs(sg[key], ref[key]) for key in ref},
        # Omitted writes may have subtraction roundoff. Their forget factors still
        # affect earlier writes, and the exact mixed branch legitimately uses K/V.
        omitted_state_grad_max_abs={
            key: float(grad[:, excluded].abs().max())
            for key, grad in sg.items()
            if key != "forget"
        },
        mixed_grad_max_abs={key: _abs(*pair) for key, pair in mixed.items()},
        mixed_grad_l2_by_input={key: prior._relative(*pair) for key, pair in mixed.items()},
    )
    return stats


def _measure(spec, truth, *, paired, exact):
    case, policy, seed = spec
    p, chosen, key, value, query, f, w, lk, lv = prior._sample(case, seed)
    k, v, q = (t.float().requires_grad_() for t in (key, value, query))
    f = f.requires_grad_() if "forget" in prior.GATES[policy] else None
    w = w.requires_grad_() if "write" in prior.GATES[policy] else None
    data = (k, v, f, w)
    active = [t for t in data if t is not None]
    bank = readout(data, list(_cuts(p, chosen, paired)), exact=exact)
    _check(bank, k, v, p, chosen)
    state, rk, rv, valid, count = (x[:, -1:] for x in bank)
    bias = 0.5 + math.log(min(1, 80 / ((p - 3) * 16)))
    linear = model.phi(q.view(1, 1, 1, -1, 64)) @ state
    out = model.read_partition(
        q,
        state,
        torch.cat((rk, lk.float()), 3),
        torch.cat((rv, lv.float()), 3),
        torch.cat((valid, torch.ones(1, 1, 32, dtype=torch.bool)), -1),
        torch.full_like(q[..., :1], bias),
        count > 0,
    )[0]
    g = torch.Generator().manual_seed(3470)
    standard = prior._gradients(state, (k, v), torch.ones_like(state) / state.numel(), True)
    sg = prior._gradients(state, active, torch.randn(state.shape, generator=g), True)
    mg = prior._gradients(out, [*active, q], torch.randn(out.shape, generator=g), False)
    if any(t[:, p:].count_nonzero() for t in (*standard, *sg, *mg[:-1])):
        raise ValueError("future gradient at the final read")
    candidate = dict(
        state=state.detach(),
        mass=linear[..., -1].detach(),
        mixed=out.detach(),
        standard=torch.cat([z.flatten() for z in standard]),
        state_grad=dict(zip(("k", "v", *prior.GATES[policy]), sg, strict=True)),
        mixed_grad=torch.cat([z.flatten() for z in mg]),
    )
    return _metrics(candidate, truth, [p - 1, *chosen])


def _reduce(rows, name=""):
    """Maxima over active inputs, except counts (sum) and query minimum. Never skip NaNs."""
    if isinstance(rows[0], dict):
        keys = sorted(set().union(*(row.keys() for row in rows)))
        for row in rows:
            if set(keys) - row.keys() - {"forget", "write"}:
                raise ValueError(f"missing metric in {name}")
        return {key: _reduce([row[key] for row in rows if key in row], key) for key in keys}
    if not all(math.isfinite(x) for x in rows):
        raise ValueError(f"nonfinite metric {name}")
    if name.startswith("nonpositive"):
        return sum(rows)
    return min(rows) if name == "query_min" else max(rows)


def _inputs():
    raw = Path(original.__file__).with_name("numerical.json").read_bytes()
    if sha256(raw).hexdigest() != INPUT:
        raise ValueError("changed reference")
    rows = json.loads(raw)["cases"]
    specs = [(row["case"], row["policy"], seed) for row in rows for seed in row["seeds"]]
    if len(specs) != 47 or len(set(specs)) != 47:
        raise ValueError("wrong cohort")
    return rows


def stress():
    if (
        not __debug__
        or torch.get_num_threads() != 1
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or torch.get_default_dtype() != torch.float32
        or torch.get_default_device().type != "cpu"
    ):
        raise ValueError("single CPU thread, FP32 defaults, hidden CUDA and assertions required")
    cases, summaries = [], []
    for row in _inputs():
        key = {k: row[k] for k in ("case", "policy", "seeds")}
        baseline, trials = [], []
        for seed in key["seeds"]:
            spec = (key["case"], key["policy"], seed)
            truth = prior._run(*spec, "fp64")
            baseline.append(prior._compare(original.online(*spec), truth))
            trial = {"old_over_retained_mass": _condition(spec, truth)}
            for name, paired in (("single", False), ("pairs", True)):
                trial[name] = {
                    mode: _measure(spec, truth, paired=paired, exact=exact)
                    for mode, exact in (("fp32_pages", False), ("fp64_pages", True))
                }
            trials.append(trial)
        if _reduce(baseline) != row["online"]:
            raise ValueError(f"original online comparison changed for {key}")
        summary = _reduce(trials)
        summaries.append(summary)
        cases.append({**key, **summary})
    return dict(
        source=INPUT,
        device="cpu",
        torch=str(torch.__version__),
        cases=cases,
        extrema=_reduce(summaries),
        inputs=47,
        candidate_final_reads=47 * 4,
        query_vectors_per_final_read=160,
        final_read_only=True,
        hardware_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(stress(), allow_nan=False, sort_keys=True, indent=2))
