"""Matched AR controls. Missing retrieval metrics are unavailable by construction."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from data import Bundle, PANEL, TOKENIZER, check, sha
from evaluate import DOMAINS, language_indices, panel, probe
from . import development as dev, linked

UNROUTED = ("dense", "window", "linear")
ROUTED = ("sparse", "hybrid")
ROUTE_FIELDS = ("region_hit", "candidate_hit", "shortlist_hit", "hit")


def _metric(family):
    check(family in UNROUTED + ROUTED, "unknown control")
    return "unavailable" if family in UNROUTED else "shortlist_induced_top4"


@torch.no_grad()
def score_suffix(m, seq, suffix=dev.SUFFIX):
    """hidden_causal emits a shifted hidden state that predicts the same-index label."""
    check(
        not m.training
        and m.cfg.decoder == "ar"
        and seq.ndim == 2
        and seq.dtype == torch.long
        and seq.device == m.bos.device
        and bool(((seq >= 0) & (seq < m.cfg.text_vocab)).all()),
        "control text",
    )
    b, n = seq.shape
    check(
        b and 32 <= suffix < n <= m.cfg.max_seq and suffix % 32 == n % 32 == 0, "unaligned suffix"
    )
    state = m.commit(seq[:, :-suffix])
    tail = seq[:, -suffix:]
    h, _ = m.hidden_causal(tail, state)
    check(h.shape[:2] == tail.shape, "invalid shifted hidden states")
    ce, ok = dev._block_scores(m, h.reshape(b, -1, 32, h.size(-1)), tail.reshape(b, -1, 32))
    cols = dict(
        nll=ce.mean((1, 2)),
        first=ce[:, :, 0].mean(1),
        accuracy=ok.float().mean((1, 2)),
        first_accuracy=ok[:, :, 0].float().mean(1),
    )
    values = torch.stack(list(cols.values()), 1)
    check(bool(torch.isfinite(values).all()), "nonfinite control scores")
    return [dict(zip(cols, row, strict=True)) for row in values.tolist()]


def _rows(m, docs, domain, start, cap, lengths):
    x = dev._tensor(m, docs[:, -cap:])
    short = score_suffix(m, x[:, -4096:])
    full = score_suffix(m, x)
    return [
        dict(
            domain=domain,
            id=start + i,
            span=cap,
            source=dev._digest(doc[-cap:]),
            suffix=dev._digest(doc[-dev.SUFFIX :]),
            tokens=dev.SUFFIX,
            bytes=dev.byte_count(doc[-dev.SUFFIX :], lengths),
            short=short[i],
            long=full[i],
        )
        for i, doc in enumerate(docs)
    ]


def _next(m, state, seed):
    """Greedy first four answers on the actual deployed control prefix."""
    y = m.bos.new_empty((1, 0), dtype=torch.long)
    diag = {}
    for k in range(4):
        logits, _, pages, _ = m.predict(
            state, seed=seed, generate=False, prefix=y, diagnostics=diag if k == 0 else None
        )
        check(bool(torch.isfinite(logits).all()), "invalid control generation")
        if k == 0:
            first = logits
            route = {}
            if m.cfg.family in ROUTED:
                check(
                    all(key in diag for key in ("regions", "candidates", "shortlist")),
                    "missing route",
                )
                route = {
                    key: dev._diag_values(diag, key)
                    for key in ("regions", "candidates", "shortlist")
                }
                route["pages"] = [p for p in pages[0].tolist() if p >= 0]
                check(
                    len(set(route["pages"])) == len(route["pages"]) <= 2
                    and len(route["regions"]) <= 4,
                    "invalid control route",
                )
        y = torch.cat((y, logits.argmax(-1, keepdim=True)), 1)
    return y[0], first, route


def _retrieval(m, doc, n, d, j):
    prompts, targets, pos = probe(doc, n, j, 4200 + d * 100 + j)
    outputs = []
    for i, x in enumerate(prompts):
        state = m.commit(dev._tensor(m, x[None]))
        result, first, route = _next(m, state, 9000 + d * 20 + j)
        outputs.append(result.tolist())
        if i == 0:
            main = dict(
                first=int(first.argmax(-1).item() == targets[0, 0]),
                nll=float(F.cross_entropy(first, dev._tensor(m, targets[0, :1]))),
            )
            if route:
                main.update(
                    region_hit=int(pos // 128 in route["regions"]),
                    candidate_hit=int(pos // 16 in route["candidates"]),
                    shortlist_hit=int(pos // 16 in route["shortlist"]),
                    hit=int(pos // 16 in route["pages"]),
                )
            else:
                main.update(dict.fromkeys(ROUTE_FIELDS))
    ok = [int(a == y.tolist()) for a, y in zip(outputs, targets, strict=True)]
    gap = n - 40 - pos - 12
    check(n != 524288 or gap > 262144, "short evidence distance")
    return dict(
        domain=DOMAINS[d],
        id=j,
        span=n,
        source=dev._digest(prompts),
        gap=gap,
        exact=ok[0],
        removed=ok[1],
        latest=ok[2],
        unrelated=ok[3],
        stale=int(outputs[2] == targets[0].tolist()),
        **main,
    )


def _identity(family, world, protocol):
    return dict(
        family=family,
        world=world,
        protocol=protocol,
        decoder="ar",
        split="development",
        region_metric=_metric(family),
        panel=PANEL,
        tokenizer=TOKENIZER,
    )


@torch.no_grad()
def evaluate(m, root, rank, world, n, retrieve=True):
    check(type(retrieve) is bool and n in dev.CAPS and 0 <= rank < world, "invalid control request")
    dev_docs = panel(root)
    lengths = dev.byte_lengths(root.parent / "hl-next16/raw/tokenizer.json")
    rows = []
    for d, domain in enumerate(DOMAINS):
        for start in range(rank * 2, 64, world * 2):
            rows.extend(
                _rows(m, dev_docs[d, start : start + 2, :16384], domain, start, 16384, lengths)
            )
    trials = []
    constructed = []
    if retrieve:
        if n > 16384:
            path = root / "long-dev"
            check(sha(path / "release.json") == dev.LONG_DEV, "wrong long development release")
            extended = Bundle(path)
            indices = language_indices(extended.rows)
        for d, domain in enumerate(DOMAINS[:2]):
            for j in range(rank, 20, world):
                if n > 16384:
                    doc = extended.x[indices[d][j]]
                    constructed.extend(_rows(m, doc[None], domain, j, n, lengths))
                else:
                    doc = dev_docs[d, j]
                trials.append(_retrieval(m, doc, n, d, j))
    return dict(
        **_identity(m.cfg.family, world, dev.VERSION),
        span=n,
        retrieve=retrieve,
        rank=rank,
        rows=rows,
        trials=trials,
        constructed=constructed,
    )


def _validate(parts, protocol, **extra):
    family = parts[0]["family"]
    identity = dict(**_identity(family, len(parts), protocol), **extra)
    check(
        sorted(p["rank"] for p in parts) == list(range(len(parts)))
        and all(all(p[k] == v for k, v in identity.items()) for p in parts),
        "invalid control shards",
    )
    return identity


def _language(rows, span):
    check(
        all(r["tokens"] == dev.SUFFIX and r["bytes"] > 0 and r["span"] == span for r in rows),
        "suffix",
    )
    result = {}
    for key in ("long", "short"):
        values = {
            k: float(np.mean([r[key][k] for r in rows]))
            for k in ("nll", "first", "accuracy", "first_accuracy")
        }
        check(
            all(math.isfinite(v) and v >= 0 for v in values.values())
            and max(values["accuracy"], values["first_accuracy"]) <= 1,
            "control language metrics",
        )
        values["perplexity"] = math.exp(values["nll"])
        values["bits_per_byte"] = (
            values["nll"] * len(rows) * dev.SUFFIX / (sum(r["bytes"] for r in rows) * math.log(2))
        )
        result[key] = values
    result["short_minus_full_nll"] = result["short"]["nll"] - result["long"]["nll"]
    return result


def aggregate(parts):
    span, retrieve = parts[0]["span"], parts[0]["retrieve"]
    identity = _validate(parts, dev.VERSION, span=span, retrieve=retrieve)
    check(span in dev.CAPS and type(retrieve) is bool, "control span")
    routed = identity["family"] in ROUTED
    rows = dev._ordered(parts, "rows", DOMAINS, 64)
    trials = dev._ordered(parts, "trials", DOMAINS[:2], 20 if retrieve else 0)
    constructed = dev._ordered(
        parts, "constructed", DOMAINS[:2], 20 if retrieve and span > 16384 else 0
    )
    metrics = _language(rows, 16384)
    domains = {}
    for d in DOMAINS:
        summary = domains[d] = _language([r for r in rows if r["domain"] == d], 16384)
        if d in DOMAINS[:2] and trials:
            t = [r for r in trials if r["domain"] == d]
            for key in (*ROUTE_FIELDS, "exact", "removed", "latest", "unrelated", "stale", "first"):
                if key in ROUTE_FIELDS and not routed:
                    check(all(r[key] is None for r in t), "routing unavailable")
                    summary[key] = None
                else:
                    check(all(r[key] in (0, 1) for r in t), "invalid binary observations")
                    summary[key] = sum(r[key] for r in t)
            check(
                all(
                    r["span"] == span
                    and r["gap"] > (262144 if span == 524288 else 0)
                    and math.isfinite(r["nll"])
                    for r in t
                ),
                "control retrieval",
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
                    [r for r in constructed if r["domain"] == d], span
                )
    return dict(
        **identity,
        domains=domains,
        denoise=None,
        metrics=metrics,
        causal=metrics["long"]["nll"],
        first=metrics["long"]["first"],
        rows=rows,
        trials=trials,
        constructed=constructed,
        routing_available=routed,
    )


def gate(report, reference):
    dev._paired(report, reference)
    family = report["family"]
    check(
        family == reference["family"]
        and report["region_metric"] == _metric(family)
        and report["decoder"] == reference["decoder"] == "ar",
        "unmatched control",
    )
    for d in DOMAINS:
        v = report["domains"][d]
        if d in DOMAINS[:2]:
            if v["net"] < 2:
                return False
            if family in ROUTED and v["region_hit"] < 14:
                return False
            if family in UNROUTED:
                check(v["region_hit"] is None, "unavailable region credit")
        if not 0 <= v["short"]["nll"] <= 1.02 * reference["domains"][d]["short"]["nll"]:
            return False
    return True


@torch.no_grad()
def score_document(m, tokens, annotations, task, seed):
    state = None
    cursor = 0
    rows = []
    for i, ann in enumerate(annotations):
        a, b = ann["answer"]
        check(
            cursor < a and a % 32 == 0 and 3 <= b - a <= 4 and b <= len(tokens), "answer alignment"
        )
        state = m.commit(dev._tensor(m, tokens[None, cursor:a]), state)
        cursor = a
        generated, first, route = _next(m, state, seed + i)
        target = dev._tensor(m, tokens[a:b])
        logits = [first]
        for k in range(1, len(target)):
            logits.append(
                m.predict(state, seed=seed + i, prefix=target[None, :k], generate=False)[0]
            )
        nll = F.cross_entropy(torch.cat(logits), target, reduction="none")
        check(bool(torch.isfinite(nll).all()), "bad linked evaluation")
        learned = dict(
            first_nll=float(nll[0]),
            causal_nll=float(nll.mean()),
            first=int(first.argmax(-1) == target[0]),
            exact=int((generated[: b - a] == target).all()),
        )
        evidence = ann["evidence"]
        if task == "update":
            learned["stale"] = int(
                generated.tolist() == tokens[evidence[0] + 8 : evidence[0] + 12].tolist()
            )
        required = linked.required_pages(task, evidence)
        counts = dict.fromkeys(("selected", "region", "shortlist", "stale_page"))
        if route:
            counts.update(
                selected=sum(p in route["pages"] for p in required),
                region=sum(p // 8 in route["regions"] for p in required),
                shortlist=sum(p in route["shortlist"] for p in required),
                stale_page=int(task == "update" and evidence[0] // 16 in route["pages"]),
            )
        rows.append(dict(query=i, tokens=b - a, pages=len(required), learned=learned, **counts))
    return rows


def linked_evaluate(m, root, rank, world, oracle=False):
    check(not oracle and not m.training, "control development uses deployed routes only")
    records = []
    for meta, tokens, ann in linked.documents(root, rank, world):
        seed = 210000 + linked.LANGUAGES.index(meta["domain"]) * 10000 + meta["id"] * 100
        rows = score_document(m, tokens, ann, meta["task"], seed)
        records.append(dict(**meta, answers=rows))
    return dict(
        **_identity(m.cfg.family, world, linked.VERSION), rank=rank, oracle=False, records=records
    )


def _unrouted_summary(records):
    rows = [r for doc in records for r in doc["answers"]]
    n = len(rows)
    num = sum(r["tokens"] for r in rows)
    learned = {k: sum(r["learned"][k] for r in rows) / n for k in ("first", "exact", "first_nll")}
    learned["causal_nll"] = sum(r["learned"]["causal_nll"] * r["tokens"] for r in rows) / num
    updates = [r for r in rows if "stale" in r["learned"]]
    if updates:
        learned["stale_rate"] = sum(r["learned"]["stale"] for r in updates) / len(updates)
    return dict(
        documents=len(records),
        queries=n,
        tokens=num,
        learned=learned,
        region_recall=None,
        shortlist_recall=None,
        page_recall=None,
        hit_all=None,
        complete_hits=None,
        exact_given_all=None,
        stale_page_rate=None,
    )


def linked_aggregate(parts):
    identity = _validate(parts, linked.VERSION, oracle=False)
    if identity["family"] in ROUTED:
        return dict(
            linked.linked_aggregate(parts), family=identity["family"], routing_available=True
        )
    docs = sorted(
        [d for p in parts for d in p["records"]],
        key=lambda d: (DOMAINS.index(d["domain"]), d["id"]),
    )
    check(
        [(DOMAINS.index(d["domain"]), d["id"], d["task"]) for d in docs] == linked._inventory()
        and linked._commitment(docs) == linked.BINDINGS,
        "unmatched linked controls",
    )
    for d in docs:
        check([r["query"] for r in d["answers"]] == list(range(16)), "incomplete linked controls")
        for r in d["answers"]:
            a = r["learned"]
            check(
                all(r[k] is None for k in ("selected", "region", "shortlist", "stale_page"))
                and r["tokens"] in (3, 4)
                and a["first"] in (0, 1)
                and a["exact"] in (0, 1)
                and ("stale" in a) == (d["task"] == "update")
                and all(math.isfinite(v) and v >= 0 for v in a.values()),
                "invalid control answer",
            )
    overall = _unrouted_summary(docs)
    check(overall["tokens"] == 1999, "answer inventory")
    return dict(
        **identity,
        bindings=linked.BINDINGS,
        overall=overall,
        records=docs,
        paired={},
        routing_available=False,
        tasks={k: _unrouted_summary([r for r in docs if r["task"] == k]) for k in linked.TASKS},
        languages={
            d: _unrouted_summary([r for r in docs if r["domain"] == d]) for d in DOMAINS[:2]
        },
    )
