"""Independent memory design and matched context controls.

All functions operate on caller-supplied data. There is no launcher or loader for a
sealed corpus. Use a separate audited release for each source kind and split.
"""

import hashlib
import json
import re

import numpy as np
import torch
from torch.nn import functional as F

from data import TOKENIZER, check
from evaluate import DOMAINS
from .development import CAPS, SUFFIX, _diag_values, _digest, _region_metric, _tensor, score_suffix
from . import controls
from .inference import Context, _commit, read

VERSION = "bilingual-memory-v1"
LANGUAGES = DOMAINS[:2]
KINDS = ("natural", "constructed")
CONDITIONS = ("intact", "removed", "updated", "unrelated_before", "unrelated_after")
FIELDS = (
    "retained",
    "region_hit",
    "candidate_hit",
    "shortlist_hit",
    "hit",
    "first",
    "exact",
    "removed",
    "latest",
    "stale",
    "latest_hit",
    "stale_hit",
    "unrelated_before",
    "unrelated",
)
FAR = 262144
ROUTING = (
    "retained",
    "region_hit",
    "candidate_hit",
    "shortlist_hit",
    "hit",
    "latest_hit",
    "stale_hit",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def is_hash(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def schedule(inventory, *, kind, split, audit_sha256, expected=None):
    """Freeze 200 independent document clusters per language and context.

    Inventory entries carry SHA-256 commitments for token content (source) and
    all member document families. The audit is an independently reviewed record
    of train/development exclusion and near-duplicate checks. Metadata cannot
    establish external provenance by itself.
    """
    check(
        split in ("development", "confirmation") and kind in KINDS and is_hash(audit_sha256),
        "missing corpus audit",
    )
    seen = set()
    docs = set()
    groups = {(d, n): [] for d in LANGUAGES for n in CAPS}
    for row in inventory:
        group = (row["domain"], row["span"])
        families = row["members"]
        source = row["source"]
        check(
            group in groups
            and type(families) is list
            and families
            and all(is_hash(h) for h in families)
            and len(set(families)) == len(families)
            and not set(families).intersection(seen)
            and is_hash(source)
            and source not in docs,
            "overlapping or unrecognized document",
        )
        check(kind != "natural" or len(families) == 1, "constructed stream in natural cohort")
        seen.update(families)
        docs.add(source)
        groups[group].append((source, digest(sorted(families))))
    rows = []
    for (domain, n), items in groups.items():
        check(len(items) == 200, "need exactly 200 independent documents per stratum")
        ordered = sorted(items, key=lambda x: digest([VERSION, split, domain, n, x[0]]))
        for i, (source, families) in enumerate(ordered):
            seed = int(digest([VERSION, split, domain, n, source, "binding"])[:8], 16)
            rows.append(
                dict(
                    domain=domain,
                    span=n,
                    depth=i // 20,
                    source=source,
                    families=families,
                    seed=seed,
                    kind=kind,
                    split=split,
                )
            )
    identity = dict(
        protocol=VERSION, kind=kind, split=split, audit=audit_sha256, tokenizer=TOKENIZER, rows=rows
    )
    seal = digest(identity)
    if split == "confirmation" or expected is not None:
        check(seal == expected, "unlocked memory inventory")
    return dict(**identity, sha256=seal)


def _placement(n, depth, rng):
    check(
        type(depth) is int and 0 <= depth < 10 and n % 128 == 0 and n >= 4096,
        "invalid memory stratum",
    )
    starts = np.arange(16, n - 192, 16)
    gaps = n - 40 - (starts + 12)
    possible = starts[(10 * gaps) // n == depth]
    check(len(possible) > 0, "empty depth interval")
    p = int(rng.choice(possible))
    later = p + 16 * ((n - 40 - p) // 32)
    check(p + 32 <= later and later + 16 <= n - 40, "overlap")
    return p, later


def _bindings(doc, rng):
    raw = doc.tobytes()
    for _ in range(64):
        pool = np.unique(doc[rng.integers(0, len(doc), size=1024)])
        if len(pool) < 28:
            continue
        chunks = np.split(rng.choice(pool, 28, replace=False), [8, 12, 16, 24])
        if all(t.tobytes() not in raw for t in chunks):
            return chunks
    raise ValueError("no fresh binding in this document")


def construct(doc, spec):
    """Generate depth-controlled interventions. The final 32-token answer block is absent."""
    n = spec["span"]
    check(
        doc.shape == (n,) and doc.dtype == np.dtype("<u4") and _digest(doc) == spec["source"],
        "wrong source",
    )
    rng = np.random.default_rng(spec["seed"])
    p, later = _placement(n, spec["depth"], rng)
    key, answer, alt, other, fixed = _bindings(doc, rng)
    prompts = np.tile(doc[:-32], (5, 1))
    prompts[:, p : p + 12] = np.r_[key, answer]
    prompts[:, p + 16 : p + 28] = np.r_[other, fixed]
    prompts[1, p : p + 12] = doc[p : p + 12]
    prompts[[2, 4], later : later + 12] = np.r_[key, alt]
    prompts[:3, -8:] = key
    prompts[3:, -8:] = other
    gap = n - 40 - (p + 12)
    check(
        gap * 10 // n == spec["depth"] and (n != 524288 or (gap > FAR) == (spec["depth"] >= 5)),
        "unmatched distance",
    )
    return prompts, (answer, answer, alt, fixed, fixed), p, later


def _branches(m, prompts, p, later, seed):
    """Branch only on 4,096-token boundaries, preserving the deployed prefix schedule."""
    a = p // 4096 * 4096
    b = later // 4096 * 4096
    c = (prompts.shape[1] - 8) // 4096 * 4096

    def advance(i, start, stop, state):
        if start == stop:
            return state
        return _commit(m, _tensor(m, prompts[i : i + 1, start:stop]), state, (seed,))

    common = advance(0, 0, a, None)
    shared = advance(0, a, b, common)
    original = advance(0, b, c, shared)
    changed = advance(2, b, c, shared)
    absent = advance(1, a, c, common)
    for i, state in enumerate((original, absent, changed, original, changed)):
        final = advance(i, c, prompts.shape[1], state)
        yield Context(final, m.bos.new_empty((1, 0), dtype=torch.long), (seed,), prompts.shape[1])


@torch.no_grad()
def evaluate_trial(m, doc, spec):
    """Score one trial using deployed routes without oracle overrides."""
    prompts, answers, p, later = construct(doc, spec)
    n = spec["span"]
    check(n <= m.cfg.max_seq and int(doc.max()) < m.cfg.text_vocab, "unsupported context")
    correct = []
    for i, ctx in enumerate(_branches(m, prompts, p, later, spec["seed"])):
        first, output, pages, diag, _ = read(m, ctx, generate=True)
        generated = output[0, :4].tolist()
        correct.append(int(generated == answers[i].tolist()))
        selected = pages[0].tolist()
        if i == 0:
            needed = p // 16
            available = getattr(m.cfg, "retrieval", None) != "none" and (
                getattr(m.cfg, "correction", None) != "evicted"
                or needed >= ctx.length // 16 - m.cfg.resident_pages
            )
            target = _tensor(m, answers[0][:1])
            primary = dict(
                retained=int(available),
                region_hit=int(p // 128 in _diag_values(diag, "regions")),
                candidate_hit=int(needed in _diag_values(diag, "candidates")),
                shortlist_hit=int(needed in _diag_values(diag, "shortlist")),
                hit=int(needed in selected),
                first=int(first.argmax(-1) == target[0]),
                first_nll=float(F.cross_entropy(first, target)),
            )
        if i == 2:
            update = dict(
                stale=int(generated == answers[0].tolist()),
                latest_hit=int(later // 16 in selected),
                stale_hit=int(p // 16 in selected),
            )
    region = controls._metric(m.cfg.family) if hasattr(m.cfg, "family") else _region_metric(m)
    if region == "unavailable":
        for key in ROUTING:
            (primary if key in primary else update)[key] = None
    return dict(
        **spec,
        **primary,
        **update,
        region_metric=region,
        gap=n - 40 - p - 12,
        latest_gap=n - 40 - later - 12,
        prompt=_digest(prompts),
        exact=correct[0],
        removed=correct[1],
        latest=correct[2],
        unrelated_before=correct[3],
        unrelated=correct[4],
    )


def _metrics(rows):
    n = len(rows)
    check(n > 0, "empty memory cohort")
    routed = rows[0]["region_metric"] != "unavailable"
    values = {
        k: sum(r[k] for r in rows) / n if routed or k not in ROUTING else None for k in FIELDS
    }
    hits = sum(r["hit"] for r in rows) if routed else None
    prior = sum(r["unrelated_before"] for r in rows)
    return dict(
        n=n,
        **values,
        net_exact=values["exact"] - values["removed"],
        first_nll=float(np.mean([r["first_nll"] for r in rows])),
        min_gap=min(r["gap"] for r in rows),
        max_gap=max(r["gap"] for r in rows),
        hit_denominator=hits,
        exact_given_hit=sum(r["hit"] * r["exact"] for r in rows) / hits if hits else None,
        unrelated_denominator=prior,
        unrelated_preserved=(
            sum(r["unrelated_before"] * r["unrelated"] for r in rows) / prior if prior else None
        ),
    )


def aggregate(records, manifest):
    """Fail on missing, mixed, contaminated or duplicated evidence."""
    check(
        manifest["sha256"] == digest({k: v for k, v in manifest.items() if k != "sha256"})
        and manifest["protocol"] == VERSION
        and manifest["tokenizer"] == TOKENIZER,
        "invalid manifest",
    )
    lookup = {r["source"]: r for r in records}
    check(len(records) == len(lookup) == len(manifest["rows"]) == 2000, "incomplete memory records")
    rows = []
    for spec in manifest["rows"]:
        r = lookup.get(spec["source"])
        check(
            r and r["region_metric"] in ("unavailable", "coarse_top4", "shortlist_induced_top4"),
            "missing or invalid route",
        )
        routed = r["region_metric"] != "unavailable"
        check(
            all(r[k] == v for k, v in spec.items())
            and is_hash(r["prompt"])
            and all(r[k] in (0, 1) if routed or k not in ROUTING else r[k] is None for k in FIELDS)
            and 0 <= r["first_nll"] < float("inf")
            and 0 < r["latest_gap"] < r["gap"]
            and 10 * r["gap"] // r["span"] == r["depth"]
            and r["latest"] + r["stale"] <= 1
            and (not routed or r["hit"] <= r["retained"]),
            "bad trial",
        )
        rows.append(r)
    check(
        len({r["prompt"] for r in rows}) == len(rows)
        and len({r["region_metric"] for r in rows}) == 1,
        "unmatched routes or repeated prompts",
    )
    grouped = {}
    for d in LANGUAGES:
        subset = [r for r in rows if r["domain"] == d]
        lengths = {}
        for n in CAPS:
            part = [r for r in subset if r["span"] == n]
            bins = [[r for r in part if r["depth"] == i] for i in range(10)]
            check(all(len(b) == 20 for b in bins), "imbalanced trials")
            lengths[str(n)] = dict(overall=_metrics(part), by_depth=[_metrics(b) for b in bins])
        far = [r for r in subset if r["span"] == 524288 and r["gap"] > FAR]
        check(len(far) == 100 and all(r["depth"] >= 5 for r in far), "invalid >262K cohort")
        grouped[d] = dict(overall=_metrics(subset), lengths=lengths, far=_metrics(far))
    return dict(
        manifest=manifest["sha256"],
        kind=manifest["kind"],
        split=manifest["split"],
        region_metric=rows[0]["region_metric"],
        languages=grouped,
        overall=_metrics(rows),
    )


def context_controls(doc, seed, replacements=()):
    """Counterfactuals for the same suffix. Evidence spans require independent annotations."""
    n = len(doc)
    check(n >= 8192 and n % 128 == 0 and doc.ndim == 1 and doc.dtype == np.dtype("<u4"), "context")
    rng = np.random.default_rng(seed)
    far = doc[:-4096].reshape(-1, 128)
    order = rng.permutation(len(far))
    check(not np.array_equal(order, np.arange(len(far))), "identity shuffle")
    shuffled = doc.copy()
    shuffled[:-4096] = far[order].flatten()
    modes = dict(short=doc[-4096:], full=doc, shuffled=shuffled)
    if replacements:
        removed = doc.copy()
        last = 0
        for start, stop, neutral in replacements:
            check(
                last <= start < stop <= n - 4096
                and neutral.dtype == doc.dtype
                and neutral.shape == (stop - start,)
                and not np.array_equal(doc[start:stop], neutral),
                "invalid annotated removal",
            )
            removed[start:stop] = neutral
            last = stop
        modes["removed"] = removed
    return modes


@torch.no_grad()
def score_context(m, doc, kind, seed, replacements=()):
    check(kind in KINDS, "declare natural or constructed context")
    contexts = context_controls(doc, seed, replacements)
    scores = {}
    for key, x in contexts.items():
        check(np.array_equal(x[-SUFFIX:], doc[-SUFFIX:]), "altered target suffix")
        scorer = controls.score_suffix if hasattr(m.cfg, "family") else score_suffix
        scores[key] = scorer(m, _tensor(m, x[None]))[0]
    return dict(
        kind=kind,
        span=len(doc),
        source=_digest(doc),
        suffix=_digest(doc[-SUFFIX:]),
        controls={key: _digest(x) for key, x in contexts.items()},
        scores=scores,
    )
