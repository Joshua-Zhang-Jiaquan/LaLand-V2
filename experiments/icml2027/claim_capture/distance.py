"""Private controlled-memory witness for one custodian-supplied five-prompt matrix.

Freeze the routing, prediction and full vector together under the checkpoint and
source identity before opening any targets. Validation alone cannot authenticate
a normalized vector exchanged for another vector with the same argmax.
"""

import numpy as np
import torch
from torch.nn import functional as F

from claim_audit.protocol import TEXT_VOCAB, integer, keys, tokens
from data import check
from evaluation import long_context as mem

SPEC = ("domain", "span", "depth", "source", "families", "seed", "kind", "split")
ROUTING = (*SPEC, *mem.ROUTING, "region_metric", "gap", "latest_gap", "prompt")
# Absolute tolerances in nats. The second applies to parity checks against the
# original first-token FP32 cross-entropy, never to an answer-dependent model call.
LOG_MASS_ATOL = 1e-5
NLL_ATOL = 1e-5


def _placement(spec):
    keys(spec, SPEC)
    n, depth = spec["span"], spec["depth"]
    check(
        all(type(spec[k]) is str for k in ("domain", "source", "families", "kind", "split"))
        and spec["domain"] in mem.LANGUAGES
        and spec["kind"] in mem.KINDS
        and spec["split"] in ("development", "confirmation")
        and integer(n)
        and n in mem.CAPS
        and integer(depth)
        and depth < 10
        and mem.is_hash(spec["source"])
        and mem.is_hash(spec["families"])
        and integer(spec["seed"]),
        "invalid memory stratum",
    )
    binding = [mem.VERSION, spec["split"], spec["domain"], n, spec["source"], "binding"]
    check(spec["seed"] == int(mem.digest(binding)[:8], 16), "unmatched binding seed")
    p, later = mem._placement(n, depth, np.random.default_rng(spec["seed"]))
    gap = n - 52 - p
    check(
        gap * 10 // n == depth and (n != 524288 or (gap > mem.FAR) == (depth >= 5)),
        "unmatched distance",
    )
    return p, later


def _ids(row, count):
    values = tokens(row, count)
    check(max(values) < TEXT_VOCAB, "unassigned text ID")
    return values


def validate_blind(routing, prediction, log_probs, *, spec):
    """Check strict ungraded schemas, deployment coverage and the complete distribution."""
    p, later = _placement(spec)
    keys(routing, ROUTING)
    keys(prediction, ("prompt", "first", "generated"))
    check(
        all(type(routing[k]) is type(spec[k]) and routing[k] == spec[k] for k in SPEC)
        and integer(routing["gap"])
        and routing["gap"] == spec["span"] - 52 - p
        and integer(routing["latest_gap"])
        and routing["latest_gap"] == spec["span"] - 52 - later
        and type(routing["prompt"]) is str
        and mem.is_hash(routing["prompt"])
        and type(prediction["prompt"]) is str
        and prediction["prompt"] == routing["prompt"],
        "unpaired memory witness",
    )
    metric = routing["region_metric"]
    check(
        type(metric) is str and metric in ("unavailable", "coarse_top4", "shortlist_induced_top4"),
        "unknown region metric",
    )
    if metric == "unavailable":
        check(all(routing[k] is None for k in mem.ROUTING), "unexpected route")
    else:
        check(
            all(integer(routing[k]) and routing[k] <= 1 for k in mem.ROUTING)
            and (
                routing["hit"] <= routing["shortlist_hit"]
                <= routing["candidate_hit"] <= routing["retained"]
            ),
            "invalid route coverage",
        )
    _ids([prediction["first"]], 1)
    generated = prediction["generated"]
    check(type(generated) is list and len(generated) == len(mem.CONDITIONS), "missing intervention")
    for row in generated:
        _ids(row, 4)
    check(
        torch.is_tensor(log_probs)
        and log_probs.device.type == "cpu"
        and log_probs.layout == torch.strided
        and log_probs.dtype == torch.float32
        and log_probs.shape == (TEXT_VOCAB,)
        and log_probs.is_contiguous()
        and not log_probs.requires_grad
        and bool(torch.isfinite(log_probs).all())
        and float(log_probs.max()) <= 0
        and abs(float(torch.logsumexp(log_probs.double(), 0))) <= LOG_MASS_ATOL
        and int(log_probs.argmax()) == prediction["first"],
        "invalid first-token distribution",
    )


@torch.no_grad()
def capture(m, prompts, *, spec, prompt_sha256):
    """Use only the aligned prompts and the registered branch placement. No labels."""
    p, later = _placement(spec)
    n = spec["span"]
    check(
        not m.training and n <= m.cfg.max_seq and m.cfg.text_vocab == TEXT_VOCAB,
        "unsupported memory model",
    )
    check(
        isinstance(prompts, np.ndarray)
        and not np.ma.isMaskedArray(prompts)
        and prompts.shape == (len(mem.CONDITIONS), n - 32)
        and prompts.dtype == np.dtype("<u4")
        and type(prompt_sha256) is str
        and mem.is_hash(prompt_sha256),
        "invalid prompt matrix",
    )
    # Read the same snapshot throughout. Unsigned 32-bit integers are finite and nonnegative.
    x = np.array(prompts, copy=True, order="C", subok=False)
    check(int(x.max()) < TEXT_VOCAB and mem._digest(x) == prompt_sha256, "unmatched prompts")
    # _branches reuses these prefixes without consuming the redundant matrix cells.
    a, b, c = (offset // 4096 * 4096 for offset in (p, later, n - 40))
    check(
        all(
            np.array_equal(x[i, :end], x[j, :end])
            for i, j, end in ((1, 0, a), (2, 0, b), (3, 0, c), (4, 2, c))
        ),
        "inconsistent branch prefixes",
    )
    cfg = m.cfg
    metric = mem.controls._metric(cfg.family) if hasattr(cfg, "family") else mem._region_metric(m)
    routing = dict(
        **spec,
        region_metric=metric,
        gap=n - 52 - p,
        latest_gap=n - 52 - later,
        prompt=prompt_sha256,
    )
    prediction = dict(prompt=prompt_sha256, generated=[])
    log_probs = None
    for i, ctx in enumerate(mem._branches(m, x, p, later, spec["seed"])):
        # Release the returned continuation state immediately. Each branch is a new prompt.
        first, output, pages, diag = mem.read(m, ctx, generate=True)[:4]
        prediction["generated"].append(output[0, :4].tolist())
        if i == 0:
            check(
                first.shape == (1, TEXT_VOCAB) and first.dtype == torch.float32,
                "invalid initial logits",
            )
            prediction["first"] = int(first.argmax(-1).item())
            log_probs = F.log_softmax(first, dim=-1)[0].cpu().contiguous()
            needed = p // 16
            retained = getattr(cfg, "retrieval", None) != "none" and (
                getattr(cfg, "correction", None) != "evicted"
                or needed >= ctx.length // 16 - cfg.resident_pages
            )
            routing.update(
                retained=int(retained),
                region_hit=int(p // 128 in mem._diag_values(diag, "regions")),
                candidate_hit=int(needed in mem._diag_values(diag, "candidates")),
                shortlist_hit=int(needed in mem._diag_values(diag, "shortlist")),
                hit=int(needed in pages[0].tolist()),
            )
        if i == 2:
            selected = pages[0].tolist()
            routing.update(
                latest_hit=int(later // 16 in selected), stale_hit=int(p // 16 in selected)
            )
    if metric == "unavailable":
        routing.update(dict.fromkeys(mem.ROUTING))
    validate_blind(routing, prediction, log_probs, spec=spec)
    return routing, prediction, log_probs


def grade(routing, prediction, log_probs, target, *, spec):
    """Reviewer only, after the ungraded records and vectors have been frozen."""
    validate_blind(routing, prediction, log_probs, spec=spec)
    keys(target, ("prompt", "answer", "alternate", "fixed"))
    check(
        type(target["prompt"]) is str and target["prompt"] == prediction["prompt"],
        "unpaired memory target",
    )
    a, b, c = (_ids(target[k], 4) for k in ("answer", "alternate", "fixed"))
    check(len(set(a + b + c)) == 12, "impossible binding")
    original, removed, updated, before, after = prediction["generated"]
    return dict(
        **routing,
        first=int(prediction["first"] == a[0]),
        first_nll=-float(log_probs[a[0]]),
        exact=int(original == a),
        removed=int(removed == a),
        latest=int(updated == b),
        stale=int(updated == a),
        unrelated_before=int(before == c),
        unrelated=int(after == c),
    )
