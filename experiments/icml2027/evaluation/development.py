"""Matched development scoring for AR and masked-block models.

Single-file dependency of the training worker. The fixed panel is development only.
"""

import hashlib
import json
import math
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from data import Bundle, PANEL, TOKENIZER, check, sha
from evaluate import DOMAINS, language_indices, panel, probe

LONG_DEV = "48e2eef6d7a2ee5e257f5d14064535de99a4c039ae50f07c92a72bc409c75fbb"
CAPS = (16384, 65536, 131072, 262144, 524288)
SUFFIX = 256
VERSION = "causal-prefix-v1"


@lru_cache(maxsize=2)
def byte_lengths(path):
    """Exact ByteLevel BPE lengths, including partial UTF-8 boundary tokens."""
    check(sha(path) == TOKENIZER, "tokenizer changed")
    spec = json.loads(path.read_bytes())
    vocab = spec["model"]["vocab"]
    check(
        spec["model"]["type"] == "BPE" and spec["decoder"]["type"] == "ByteLevel",
        "need byte-aligned vocabulary",
    )
    check(len({char for token in vocab for char in token}) == 256, "byte vocabulary")
    sizes = np.zeros(len(vocab), dtype=np.int32)
    for token, index in vocab.items():
        sizes[index] = len(token)
    check(sizes.min() > 0, "incomplete byte mapping")
    sizes.flags.writeable = False
    return sizes


def byte_count(tokens, lengths):
    check(0 <= tokens.min() and tokens.max() < len(lengths), "special token in scored suffix")
    return int(lengths[tokens].sum())


def slot_logits(m, h, bank, selection, *, copy=True):
    """Use the deployed vocabulary/copy mixture wherever the model enables it."""
    if getattr(m.cfg, "copy_dim", 0):
        check(bank is not None and len(bank) == 6, "copy head needs its selected prefix pages")
        return m.score_slots(h, bank, selection, copy=copy)
    return m.logits(h[:, :, selection] if isinstance(selection, int) else h[selection])


def _metrics(logits, y):
    return F.cross_entropy(logits, y, reduction="none"), logits.argmax(-1) == y


def _block_scores(m, h, y, bank=None, *, copy=True):
    """Bound the large vocabulary projection independently of context length."""
    losses = []
    correct = []
    if getattr(m.cfg, "copy_dim", 0):
        offsets = torch.arange(y.numel(), device=y.device).view_as(y)
        for start in range(0, y.numel(), 64):
            selected = (offsets >= start) & (offsets < start + 64)
            ce, ok = _metrics(slot_logits(m, h, bank, selected, copy=copy), y[selected])
            losses.append(ce)
            correct.append(ok)
    else:
        for features, targets in zip(h.flatten(0, 2).split(64), y.flatten().split(64), strict=True):
            ce, ok = _metrics(m.logits(features), targets)
            losses.append(ce)
            correct.append(ok)
    return torch.cat(losses).view_as(y), torch.cat(correct).view_as(y)


@torch.no_grad()
def score_suffix(m, seq, suffix=SUFFIX, *, head_off=False):
    """Score every suffix token using only its strict prefix. Returns per-row metrics.

    Prepare is block-exclusive. Clean earlier blocks are the language model prefix.
    Within each block, diffusion sees only slots before k at time ceil((32-k)/8).
    AR shifts the input by one and uses triangular attention in the model.
    """
    check(not m.training, "switch to eval mode")
    check(seq.ndim == 2 and seq.dtype == torch.long and seq.device == m.bos.device, "sequence")
    b, n = seq.shape
    check(
        b and 32 <= suffix < n <= m.cfg.max_seq and suffix % 32 == n % 32 == 0, "unaligned suffix"
    )
    check(bool((seq >= 0).all()) and bool((seq < m.cfg.text_vocab).all()), "invalid text")
    offset = n - suffix
    past = m.commit(seq[:, :offset])
    x = seq[:, offset:].reshape(b, -1, 32)
    rot = m.rotation(x, offset)
    plan, bank, _, _, _ = m.prepare(x, rot, False, False, past)
    t = x.new_full(x.shape[:2], 4)
    ar = getattr(m.cfg, "decoder", "diffusion") == "ar"
    check(not head_off or getattr(m.cfg, "copy_dim", 0), "head-off requires a copy model")
    variants = (True, False) if head_off else (True,)
    losses = {k: [] for k in variants}
    accuracy = {k: [] for k in variants}
    masked = {}
    for k in range(1 if ar else 32):
        t.fill_(1 if ar else 4 - k // 8)
        observed = x
        if not ar:
            observed = x.clone()
            observed[:, :, k:] = m.cfg.mask_id
        h, _, background = m.denoise(observed, t, rot, plan, bank)
        if k == 0:
            mass = background
        for active in variants:
            if k == 0:
                full, ok = _block_scores(m, h, x, bank, copy=active)
                if ar:
                    loss, hit = full, ok
                else:
                    masked[active] = full.mean((1, 2))
                    loss, hit = full[:, :, :1], ok[:, :, :1]
            else:
                y = x[:, :, k : k + 1]
                logits = slot_logits(m, h, bank, k, copy=active).flatten(0, 1)
                loss, hit = _metrics(logits, y.flatten())
                loss, hit = loss.view_as(y), hit.view_as(y)
            losses[active].append(loss)
            accuracy[active].append(hit)
    columns = dict(background=mass.mean().expand(b))
    for active in variants:
        ce = torch.cat(losses[active], 2)
        correct = torch.cat(accuracy[active], 2)
        prefix = "" if active else "head_off_"
        summary = dict(
            nll=ce.mean((1, 2)),
            first=ce[:, :, 0].mean(1),
            accuracy=correct.float().mean((1, 2)),
            first_accuracy=correct[:, :, 0].float().mean(1),
        )
        if not ar:
            summary["masked"] = masked[active]
        columns.update({prefix + key: value for key, value in summary.items()})
    values = torch.stack(list(columns.values()), 1)
    check(bool(torch.isfinite(values).all()), "nonfinite language metrics")
    return [dict(zip(columns, row, strict=True)) for row in values.tolist()]


def _tensor(m, x):
    return torch.as_tensor(x.astype("int64"), device=m.bos.device)


def _digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<u4")).hexdigest()


def language_rows(m, docs, domain, start, cap, lengths, *, head_off=False):
    x = _tensor(m, docs[:, -cap:])
    short = score_suffix(m, x[:, -4096:], head_off=head_off)
    full = score_suffix(m, x, head_off=head_off)
    return [
        dict(
            domain=domain,
            id=start + i,
            span=cap,
            source=_digest(doc[-cap:]),
            suffix=_digest(doc[-SUFFIX:]),
            tokens=SUFFIX,
            bytes=byte_count(doc[-SUFFIX:], lengths),
            short=short[i],
            long=full[i],
        )
        for i, doc in enumerate(docs)
    ]


def _region_metric(m):
    exhaustive = getattr(m.cfg, "retrieval", "exhaustive") == "exhaustive"
    bounded = getattr(m.cfg, "correction", "surviving") == "evicted"
    return "coarse_top4" if exhaustive and not bounded else "shortlist_induced_top4"


def _diag_values(diagnostics, key):
    ids = diagnostics.get(key)
    return [] if ids is None else [i for i in ids[0, 0].tolist() if i >= 0]


@torch.no_grad()
def retrieval_row(m, doc, n, d, j):
    inputs, targets, pos = probe(doc, n, j, 4200 + d * 100 + j)
    answers = []
    for i, x in enumerate(inputs):
        state = m.commit(_tensor(m, x[None]))
        diag = {}
        first, generated, ids, mass = m.predict(state, seed=9000 + d * 20 + j, diagnostics=diag)
        check(
            bool(torch.isfinite(first).all())
            and bool(torch.isfinite(mass).all())
            and bool(((generated >= 0) & (generated < m.cfg.text_vocab)).all()),
            "nonfinite retrieval",
        )
        answers.append(generated[0, :4].tolist())
        if i == 0:
            selected = [v for v in ids[0].tolist() if v >= 0]
            coarse = _diag_values(diag, "regions")
            shortlist = _diag_values(diag, "shortlist")
            candidates = _diag_values(diag, "candidates")
            check(
                len(set(selected)) == len(selected) <= 2
                and all(v < (n - 32) // 16 for v in selected),
                "invalid retrieved page",
            )
            check(
                len(set(coarse)) == len(coarse) <= 4
                and all(v * 128 < n - 32 for v in coarse)
                and (
                    _region_metric(m) != "coarse_top4"
                    or all((v + 1) * 128 <= n - 32 for v in coarse)
                ),
                "invalid coarse region",
            )
            check(all(v < (n - 32) // 16 for v in shortlist + candidates), "noncausal candidate")
            primary = dict(
                region_hit=int(pos // 128 in coarse),
                candidate_hit=int(pos // 16 in candidates),
                shortlist_hit=int(pos // 16 in shortlist),
                hit=int(pos // 16 in selected),
                first=int(first.argmax(-1).item() == targets[0, 0]),
                nll=float(F.cross_entropy(first, _tensor(m, targets[0, :1]))),
                background=float(mass.mean()),
            )
    ok = [int(a == y.tolist()) for a, y in zip(answers, targets, strict=True)]
    gap = n - 40 - (pos + 12)
    check(n != 524288 or gap > 262144, "short evidence distance")
    return dict(
        domain=DOMAINS[d],
        id=j,
        span=n,
        source=_digest(inputs),
        gap=gap,
        exact=ok[0],
        removed=ok[1],
        latest=ok[2],
        unrelated=ok[3],
        stale=int(answers[2] == targets[0].tolist()),
        **primary,
    )


@torch.no_grad()
def evaluate(m, root, rank, world, n, retrieve=True, *, head_off=False):
    """Return one shard of the fixed panel plus optional development retrieval."""
    check(type(retrieve) is bool and n in CAPS and 0 <= rank < world, "invalid development request")
    dev = panel(root)
    lengths = byte_lengths(root.parent / "hl-next16/raw/tokenizer.json")
    rows = []
    for d, domain in enumerate(DOMAINS):
        for start in range(rank * 2, 64, world * 2):
            rows.extend(
                language_rows(
                    m,
                    dev[d, start : start + 2, :16384],
                    domain,
                    start,
                    16384,
                    lengths,
                    head_off=head_off,
                )
            )
    trials = []
    constructed = []
    if retrieve:
        if n > 16384:
            path = root / "long-dev"
            check(sha(path / "release.json") == LONG_DEV, "wrong constructed development release")
            extended = Bundle(path)
            indices = language_indices(extended.rows)
        for d, domain in enumerate(DOMAINS[:2]):
            for j in range(rank, 20, world):
                if n > 16384:
                    doc = extended.x[indices[d][j]]
                    # All context lengths end on the same suffix, unlike variable-depth probes.
                    constructed.extend(
                        language_rows(m, doc[None], domain, j, n, lengths, head_off=head_off)
                    )
                else:
                    doc = dev[d, j]
                trials.append(retrieval_row(m, doc, n, d, j))
    return dict(
        protocol=VERSION,
        split="development",
        panel=PANEL,
        tokenizer=TOKENIZER,
        decoder=getattr(m.cfg, "decoder", "diffusion"),
        region_metric=_region_metric(m),
        span=n,
        retrieve=retrieve,
        rank=rank,
        world=world,
        rows=rows,
        trials=trials,
        constructed=constructed,
    )


def _ordered(parts, key, domains, count):
    rows = sorted(
        [r for p in parts for r in p[key]], key=lambda r: (DOMAINS.index(r["domain"]), r["id"])
    )
    check(
        [(r["domain"], r["id"]) for r in rows] == [(d, i) for d in domains for i in range(count)],
        f"incomplete or duplicated {key}",
    )
    return rows


def _language(rows, decoder, span):
    check(
        all(r["tokens"] == SUFFIX and r["bytes"] > 0 and r["span"] == span for r in rows), "suffix"
    )
    result = {}
    for length in ("short", "long"):
        metrics = ["nll", "first", "accuracy", "first_accuracy", "background"]
        if decoder == "diffusion":
            metrics.append("masked")
        if any("head_off_nll" in r[length] for r in rows):
            metrics += ["head_off_" + key for key in metrics if key != "background"]
        values = np.array([[r[length][k] for k in metrics] for r in rows])
        check(
            np.isfinite(values).all() and (values >= 0).all() and (values[:, 2:4] <= 1).all(),
            "invalid language scores",
        )
        scores = dict(zip(metrics, values.mean(0).tolist(), strict=True))
        if "head_off_nll" in scores:
            scores["head_off_minus_live_nll"] = scores["head_off_nll"] - scores["nll"]
            scores["head_off_perplexity"] = math.exp(scores["head_off_nll"])
            scores["head_off_bits_per_byte"] = (
                scores["head_off_nll"]
                * len(rows)
                * SUFFIX
                / (sum(r["bytes"] for r in rows) * math.log(2))
            )
        scores["perplexity"] = math.exp(scores["nll"])
        scores["bits_per_byte"] = float(
            values[:, 0].sum() * SUFFIX / (sum(r["bytes"] for r in rows) * math.log(2))
        )
        result[length] = scores
    result["short_minus_full_nll"] = result["short"]["nll"] - result["long"]["nll"]
    return result


def aggregate(parts):
    """Validate every shard and report separate masked and strict causal losses."""
    first = parts[0]
    span, retrieve, decoder = first["span"], first["retrieve"], first["decoder"]
    identity = dict(
        protocol=VERSION,
        split="development",
        panel=PANEL,
        tokenizer=TOKENIZER,
        decoder=decoder,
        region_metric=first["region_metric"],
        span=span,
        retrieve=retrieve,
        world=len(parts),
    )
    check(
        decoder in ("ar", "diffusion")
        and span in CAPS
        and type(retrieve) is bool
        and first["region_metric"] in ("coarse_top4", "shortlist_induced_top4"),
        "protocol",
    )
    check(
        sorted(p["rank"] for p in parts) == list(range(len(parts)))
        and all(all(p[k] == v for k, v in identity.items()) for p in parts),
        "mismatched shards",
    )
    rows = _ordered(parts, "rows", DOMAINS, 64)
    trials = _ordered(parts, "trials", DOMAINS[:2], 20 if retrieve else 0)
    constructed = _ordered(
        parts, "constructed", DOMAINS[:2], 20 if retrieve and span > 16384 else 0
    )
    metrics = _language(rows, decoder, 16384)
    domains = {}
    for d in DOMAINS:
        summary = domains[d] = _language([r for r in rows if r["domain"] == d], decoder, 16384)
        if d in DOMAINS[:2] and trials:
            t = [r for r in trials if r["domain"] == d]
            for k in (
                "region_hit",
                "candidate_hit",
                "shortlist_hit",
                "hit",
                "exact",
                "removed",
                "latest",
                "unrelated",
                "stale",
                "first",
            ):
                check(all(r[k] in (0, 1) for r in t), "nonbinary retrieval score")
                summary[k] = sum(r[k] for r in t)
            check(
                all(
                    r["span"] == span
                    and r["gap"] > (262144 if span == 524288 else 0)
                    and math.isfinite(r["nll"])
                    and math.isfinite(r["background"])
                    for r in t
                ),
                "invalid retrieval score",
            )
            summary.update(
                net=summary["exact"] - summary["removed"],
                min_gap=min(r["gap"] for r in t),
                mean_nll=float(np.mean([r["nll"] for r in t])),
                exact_given_hit=(
                    sum(r["hit"] * r["exact"] for r in t) / summary["hit"]
                    if summary["hit"]
                    else None
                ),
            )
            if constructed:
                summary["constructed"] = _language(
                    [r for r in constructed if r["domain"] == d], decoder, span
                )
    return dict(
        **identity,
        domains=domains,
        denoise=metrics["long"].get("masked"),
        metrics=metrics,
        causal=metrics["long"]["nll"],
        first=metrics["long"]["first"],
        rows=rows,
        trials=trials,
        constructed=constructed,
    )


def _paired(a, b):
    for report in (a, b):
        check(
            report["protocol"] == VERSION
            and report["split"] == "development"
            and report["panel"] == PANEL
            and report["tokenizer"] == TOKENIZER,
            "development only",
        )
    check(
        len(a["rows"]) == len(b["rows"]) == 256
        and all(
            all(x[k] == y[k] for k in ("domain", "id", "source", "suffix", "tokens", "bytes"))
            for x, y in zip(a["rows"], b["rows"], strict=True)
        ),
        "unaligned suffixes",
    )


def gate(report, reference):
    _paired(report, reference)
    check(report["decoder"] == reference["decoder"], "mismatched development reference")
    for d in DOMAINS:
        v = report["domains"][d]
        ref = reference["domains"][d]
        if d in DOMAINS[:2] and (v["region_hit"] < 14 or v["net"] < 2):
            return False
        for key in ("masked", "nll") if report["decoder"] == "diffusion" else ("nll",):
            if not 0 <= v["short"][key] <= 1.02 * ref["short"][key]:
                return False
    return True


def select(a, b):
    """Development tie breaker. Confirmation uses separate paired evidence gates."""
    _paired(a, b)
    check(
        a["span"] == b["span"]
        and len(a["trials"]) == len(b["trials"]) == 40
        and [r["source"] for r in a["trials"]] == [r["source"] for r in b["trials"]],
        "unaligned retrieval",
    )
    delta = np.array(
        [x["long"]["nll"] - y["long"]["nll"] for x, y in zip(a["rows"], b["rows"], strict=True)]
    ).reshape(4, 64)
    rng = np.random.default_rng(42)
    draws = sum(v[rng.integers(0, 64, (10000, 64))].mean(1) for v in delta) / 4
    lo, hi = np.quantile(draws, [0.025, 0.975])

    def key(r):
        return (-sum(r["domains"][d]["net"] for d in DOMAINS[:2]), r["hours"])

    winner = (
        "B"
        if lo > 0
        else "A" if hi < 0 else min(("A", "B"), key=lambda k: key(a if k == "A" else b))
    )
    return dict(
        winner=winner,
        delta_A_minus_B=float(delta.mean()),
        ci=[float(lo), float(hi)],
        rule="causal nll" if lo > 0 or hi < 0 else "net recovery, then training cost",
    )
