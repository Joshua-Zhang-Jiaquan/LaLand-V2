"""Rebuild development addresses and bound a binary intervention from saved sums."""

import math
import numpy as np
import torch

from chain_dev import language, mix
from data import read, sha
from evidence_guard.gate import require
from .bounds import bound, BETA
from .gate import RULES

DENOM = 256
BLOCKS = 8
DOCS = 256


def verify_doc(row, total, matched, top, labels, use):
    """Reconcile all reconstructible private fields before evaluating a subset."""
    require(
        total.shape == matched.shape == top.shape == labels.shape == (BLOCKS, mix.ACTIVE)
        and use.shape == (BLOCKS,)
        and mix.BETA == BETA,
        "wrong document shape",
    )
    missing = matched == 0
    actual = dict(
        use_both=int(use.sum()),
        mass=float(total.sum()),
        gold_mass=float(matched.sum()),
        miss_penalty=float(-np.log1p(-BETA * total[missing]).sum()),
        correct_top=int((top == labels).sum()),
        wrong_top=int(((top != labels) & (top >= 0)).sum()),
        touched=int((total > 0).sum()),
        address_supported=int((~missing).sum()),
    )
    require(
        set(row)
        == set(actual) | {"delta", "supported_delta", "native_active", "fingerprint", "suffix"}
        and all(
            type(row[k]) == type(v) and math.isclose(row[k], v, rel_tol=0, abs_tol=1e-9)
            for k, v in actual.items()
        )
        and math.isclose(
            row["delta"], row["supported_delta"] + actual["miss_penalty"], rel_tol=0, abs_tol=1e-9
        ),
        "disagrees with text receipt",
    )


def document(row, total, matched, top, labels, use, decisions):
    verify_doc(row, total, matched, top, labels, use)
    out = {}
    for rule in RULES:
        mask = decisions[rule]
        require(mask.shape == (BLOCKS,) and mask.dtype == bool, "one decision per block")
        expand = np.broadcast_to(mask[:, None], total.shape)
        limits = bound(
            total.ravel(), matched.ravel(), expand.ravel(), row["delta"], row["native_active"]
        )
        out[rule] = dict(
            **limits._asdict(),
            accepted=int(mask.sum()),
            use_both=int(use[mask].sum()),
            touched=int((total[mask] > 0).sum()),
            mass=float(total[mask].sum()),
            top_correct=int((top[mask] == labels[mask]).sum()),
            top_wrong=int(((top[mask] >= 0) & (top[mask] != labels[mask])).sum()),
        )
    return out


@torch.inference_mode()
def collect(frozen, gates, docs, rows, cap):
    require(len(docs) == len(rows) == DOCS and cap in language.SIZES, "wrong text inventory")
    out = []
    hist = np.zeros(mix.N + 1, dtype=np.int64)
    for first in range(0, len(docs), language.BATCH):
        inputs = docs[first : first + language.BATCH, -cap:]
        pairs = [item for doc in inputs for item in mix.language_pairs(doc)[0]]
        mass, top, use, decisions = gates.score(frozen, pairs)
        complete = decisions.keep["complete"]
        hist += np.bincount(decisions.changes[complete].numpy(), minlength=len(hist))
        # Each gate is committed on the clean prefix before these labels are consulted.
        labels = torch.from_numpy(inputs[:, -DENOM:].astype("int64")).reshape(-1, 32)[
            :, : mix.ACTIVE
        ]
        total, matched = mass.total(), mass.matched(labels)
        for j in range(len(inputs)):
            part = slice(j * BLOCKS, (j + 1) * BLOCKS)
            out.append(
                document(
                    rows[first + j],
                    *[x[part].numpy() for x in (total, matched, top, labels, use)],
                    {k: v[part].numpy() for k, v in decisions.keep.items()},
                )
            )
    require(sum(r["complete"]["accepted"] for r in out) == int(hist.sum()), "complete inventory")
    return out, hist.tolist()


def interval(lo, hi, ids):
    """Bootstrap identification endpoints, without sampling unobserved native logits."""
    require(np.all(lo <= hi + 1e-10), "inverted interval")
    return dict(lower=language.interval(lo, ids), upper=language.interval(hi, ids))


def summarize(rows, rule):
    vals = [d[rule] for d in rows]
    n = len(vals)
    tokens = DENOM * n
    blocks = BLOCKS * n
    sums = {k: sum(v[k] for v in vals) for k in vals[0]}
    raw = [sums[k] / tokens for k in ("lower", "upper")]
    miss = sums["miss_penalty"] / tokens
    return dict(
        documents=n,
        tokens=tokens,
        blocks=blocks,
        accepted=sums["accepted"],
        acceptance=sums["accepted"] / blocks,
        active_documents=sum(r["touched"] > 0 for r in vals),
        accepted_documents=sum(r["accepted"] > 0 for r in vals),
        touched=sums["touched"],
        supported=sums["supported"],
        correct_top=sums["top_correct"],
        wrong_top=sums["top_wrong"],
        use_both=sums["use_both"],
        ambiguous_documents=sum(abs(r["upper"] - r["lower"]) > 1e-9 for r in vals),
        miss_penalty=miss,
        supported_delta=[x - miss for x in raw],
        nll_change=raw,
        ceiling=sums["address_ceiling"] / tokens,
        total_mass=sums["mass"] / tokens,
        wrong_mass=sums["wrong_mass"] / tokens,
    )


def review(by_cap, original):
    rng = np.random.default_rng(language.SEED)
    ids = rng.integers(0, 64, size=(4, language.DRAWS, 64))
    output = {}
    matrices = {}
    for cap in language.SIZES:
        rows, hist = by_cap[cap]
        require(len(rows) == DOCS, "missing language documents")
        table, matrices[cap] = {}, {}
        for rule in RULES:
            lo, hi = [
                np.array([r[rule][k] for r in rows]).reshape(4, 64) / DENOM
                for k in ("lower", "upper")
            ]
            matrices[cap][rule] = lo, hi
            table[rule] = dict(
                total=summarize(rows, rule),
                sampling=interval(lo, hi, ids),
                domains={
                    d: summarize(rows[64 * i : 64 * (i + 1)], rule)
                    for i, d in enumerate(language.DOMAINS)
                },
            )
        require(
            table["mixed"]["sampling"]["lower"]
            == table["mixed"]["sampling"]["upper"]
            == original[str(cap)]["equal_domain"],
            "unconditional text replay changed",
        )
        output[str(cap)] = dict(rules=table, complete_by_changed_erasures=hist)
    paired = {}
    for rule in RULES:
        a, b = matrices[4096][rule]
        c, d = matrices[16384][rule]
        paired[rule] = interval(c - b, d - a, ids)
    require(
        paired["mixed"]["lower"]
        == paired["mixed"]["upper"]
        == original["additional_change_16k_minus_4k"],
        "unpaired lengths",
    )
    output["change_16k_minus_4k"] = paired
    return output


def replay(root, text, digest, frozen, gates):
    require(torch.get_num_threads() == 1, "use one CPU thread")
    original = language.verify(text, root, digest)
    path = text / "private.json"
    saved = read(path)
    docs = language.panel(root)[:, :, :16384].reshape(DOCS, 16384)
    batches = {n: collect(frozen, gates, docs, saved[str(n)], n) for n in language.SIZES}
    require(
        sha(text / "complete.json") == digest
        and sha(path) == read(text / "complete.json")["hashes"]["private.json"],
        "changed private text records",
    )
    return review(batches, original["results"])
