"""Exact whole-block switch on the original frozen CPU generation branches."""

import math
from collections import Counter
import numpy as np
import torch

from chain_dev import mix, report
from content_reader import panel, report as stats
from data import read, sha
from evaluation import linked
from evidence_guard.gate import require
from .gate import RULES

# Post-hoc numerical sanity check only. A generated 248,070-way FP32 example
# yields ~0.00083 nats discrepancy after renormalization. Retain measured CE.
SANITY = 0.001


def query(frozen, gates, prefix, index):
    item, lexical = mix.route(prefix, index, index.size * 16)
    result = gates.score(frozen, [item])
    return (*result, int(item[2][1] != lexical[1]))


def reconcile(prepared, labels, saved):
    """Score only after the visible branch, support and all decisions have been committed."""
    mass, top, use, decisions, changed = prepared
    n = len(labels)
    y = torch.as_tensor(labels, dtype=torch.long)
    require(
        n == saved["tokens"]
        and n in (3, 4)
        and int(use) == saved["use_both"]
        and changed == saved["changed_companion"]
        and int((top[0, :n] == y).all()) == saved["addressed"],
        "answer address mismatch",
    )
    total = mass.total()[0, :n].numpy()
    matched = (mass.value[0, :n] * (mass.ids[0] == y[:, None])).sum(-1).numpy()
    native, mixed = saved["native"], saved["mixed"]
    baseline = native["first_nll"]
    derived = -math.log((1 - mix.BETA * total[0]) * math.exp(-baseline) + mix.BETA * matched[0])
    require(abs(mixed["first_nll"] - derived) < SANITY, "first-token mixture mismatch")
    penalty = -np.log1p(-mix.BETA * total[matched == 0]).sum()
    excess = (
        mixed["causal_nll"] - native["causal_nll"] + np.log1p(-mix.BETA * (total - matched)).mean()
    )
    require(excess < SANITY, "answer mixture ceiling")
    return dict(
        **saved,
        keep={k: bool(v[0]) for k, v in decisions.keep.items()},
        changes=int(decisions.changes[0]),
        support_all=bool((matched > 0).all()),
        miss_penalty=float(penalty),
        active=bool((total > 0).any()),
        initial_error=abs(mixed["first_nll"] - derived),
        ceiling_excess=max(0.0, float(excess)),
    )


def effect(row, rule):
    return row["mixed"] if row["keep"][rule] else row["native"]


def changes(doc, rule):
    out = {}
    for k in ("exact", "first", "causal_nll"):
        weighted = k == "causal_nll"
        numerator = sum(
            (effect(r, rule)[k] - r["native"][k]) * (r["tokens"] if weighted else 1) for r in doc
        )
        denominator = sum(r["tokens"] if weighted else 1 for r in doc)
        out["answer_nll" if weighted else k] = (numerator, denominator)
    return out


def numbers(docs, rule):
    rows = [r for doc in docs for r in doc]
    qty = len(rows)
    tokens = sum(r["tokens"] for r in rows)
    kept = [r for r in rows if r["keep"][rule]]
    charge = sum(r["miss_penalty"] for r in kept) / tokens
    nll = sum(effect(r, rule)["causal_nll"] * r["tokens"] for r in rows) / tokens
    baseline = sum(r["native"]["causal_nll"] * r["tokens"] for r in rows) / tokens
    flags = Counter()
    for row in rows:
        score = effect(row, rule)
        ok = score["exact"]
        first = score["first"]
        won = ok > row["native"]["exact"]
        lost = ok < row["native"]["exact"]
        address = row["addressed"]
        flags.update(
            exact=ok,
            first=first,
            stale=score.get("stale", 0),
            wins=won,
            losses=lost,
            first_only=first and not ok,
            exact_after_wrong_initial=ok and not first,
            wins_addressed=won and address,
            losses_addressed=lost and address,
            wins_changed_companion=won and row["changed_companion"],
            losses_changed_companion=lost and row["changed_companion"],
        )
    return dict(
        documents=len(docs),
        queries=qty,
        tokens=tokens,
        accepted_documents=sum(any(r["keep"][rule] for r in doc) for doc in docs),
        active_documents=sum(any(r["keep"][rule] and r["active"] for r in doc) for doc in docs),
        accepted=len(kept),
        acceptance=len(kept) / qty,
        address_right=sum(r["addressed"] for r in kept),
        address_partial_or_wrong=sum(1 - r["addressed"] for r in kept),
        all_tokens_supported=sum(r["support_all"] for r in kept),
        address_right_generation_miss=sum(r["addressed"] and not r["mixed"]["exact"] for r in kept),
        correct_without_exact_address=sum(not r["addressed"] and r["mixed"]["exact"] for r in kept),
        answer_nll=nll,
        miss_penalty=charge,
        supported_change=nll - baseline - charge,
        **flags,
    )


def grouped(strata, original=None):
    """One draw per complete document, retaining answer-length weights in every replicate."""
    require(all(strata) and len(set(map(len, strata))) == 1, "incomplete strata")
    docs = [doc for layer in strata for doc in layer]
    rows = [r for doc in docs for r in doc]
    require(all(len(doc) for doc in docs), "empty document")
    hist = np.bincount([r["changes"] for r in rows if r["keep"]["complete"]], minlength=mix.N + 1)
    table = {
        rule: dict(
            **numbers(docs, rule),
            paired=stats.paired(docs, len(strata), lambda doc: changes(doc, rule)),
        )
        for rule in RULES
    }
    if original is not None:
        for key in ("native", "mixed"):
            row = table[key]
            observed = original["totals"][key]
            require(all(row[k] == v for k, v in observed.items()), "original endpoint changed")
        require(
            all(table["mixed"]["paired"][k] == v for k, v in original["paired"].items()),
            "original paired generation estimates changed",
        )
    return dict(
        complete_by_changed_erasures=hist.tolist(),
        first_nll_mean_abs_residual=sum(r["initial_error"] for r in rows) / len(rows),
        first_nll_abs_above_1e_minus_5=sum(r["initial_error"] > 1e-5 for r in rows),
        max_ceiling_excess=max(r["ceiling_excess"] for r in rows),
        first_nll_max_abs_residual=max(r["initial_error"] for r in rows),
        rules=table,
    )


def summarize(link, single, original):
    task, languages = linked.TASKS, linked.LANGUAGES
    strata = [link[d, t] for d in languages for t in task]
    require(all(len(g) == 4 and all(len(r) == 16 for r in g) for g in strata), "linked inventory")
    first = [[[doc[0]] for doc in layer] for layer in strata]
    later = [[doc[1:] for doc in layer] for layer in strata]
    groups = original["linked"]
    links = dict(
        overall=grouped(strata, groups["overall"]),
        first=grouped(first, groups["first"]),
        later=grouped(later),
        tasks={t: grouped([link[d, t] for d in languages], groups["tasks"][t]) for t in task},
        domains={d: grouped([link[d, t] for t in task], groups["domains"][d]) for d in languages},
    )
    require(len(single) == 40, "single-key inventory")
    trials = {
        key: grouped(
            [[[doc[key]] for doc in single[start : start + 20]] for start in (0, 20)],
            original["single"][key],
        )
        for key in panel.CONDITIONS
    }

    def net(doc, k):
        return effect(doc["original"], k)["exact"] - effect(doc["removed"], k)["exact"]

    paired = {
        k: dict(
            net=sum(net(doc, k) for doc in single),
            change=stats.paired(
                single, 2, lambda doc: dict(net=(net(doc, k) - net(doc, "native"), 1))
            )["net"],
        )
        for k in RULES
    }
    return dict(linked=links, single=trials, net_out_of_40=paired)


@torch.inference_mode()
def replay(root, run, digest, frozen, gates):
    """Read only an authenticated, complete S17 development packet."""
    require(torch.get_num_threads() == 1, "use one CPU thread")
    original = report.replay(run, digest, root)
    path = run / "private.json"
    saved = read(path)
    history = {(d, t): [] for d in linked.LANGUAGES for t in linked.TASKS}
    for doc, (identity, tokens, queries) in zip(
        saved["linked"], linked.documents(root, 0, 1), strict=True
    ):
        index = mix.ConditionalIndex()
        rows = []
        for record, ann in zip(doc["answers"], queries, strict=True):
            a, b = ann["answer"]
            ready = query(frozen, gates, tokens[:a], index)
            rows.append(reconcile(ready, tokens[a:b], record))
        history[identity["domain"], identity["task"]].append(rows)
    corpus = linked.panel(root)
    singles = []
    for i, doc in enumerate(saved["single"]):
        d, j = divmod(i, 20)
        _, prefixes, labels = panel.inputs(corpus[d, j], d, j)
        scores = {}
        for name, prefix, label in zip(panel.CONDITIONS, prefixes, labels, strict=True):
            ready = query(frozen, gates, prefix, mix.ConditionalIndex())
            scores[name] = reconcile(ready, label, doc["scores"][name])
        singles.append(scores)
    require(
        sha(run / "complete.json") == digest
        and sha(path) == read(run / "complete.json")["predictions"],
        "changed private generation records",
    )
    return summarize(history, singles, original["results"])
