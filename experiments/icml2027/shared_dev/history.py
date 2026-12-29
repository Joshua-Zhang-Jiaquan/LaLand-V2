"""Measure the cost of sharing one pair against the fixed separate-reader result."""

import hashlib
import json

from chain_dev import language
from data import check
import numpy as np

from . import protocol as p, summary as s


def original(kind, path, pin):
    """Use the actual bytes referred to by the previously reviewed receipt."""
    receipt = (path / "complete.json").read_bytes()
    check(hashlib.sha256(receipt).hexdigest() == pin, "changed reference receipt")
    head = json.loads(receipt)
    expected = head["predictions"] if kind == "generation" else head["hashes"]["private.json"]
    raw = (path / "private.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, "changed reference scores")
    return json.loads(raw)


def difference(node):
    """Extract only the paired difference between the two augmented scores."""
    if "metrics" in node:
        return dict(
            documents=node["documents"],
            queries=node["queries"],
            metrics={
                name: value["contrasts"]["route_copy"] for name, value in node["metrics"].items()
            },
        )
    return {k: difference(v) for k, v in node.items()}


def query(old, lexical, shared):
    check(
        all(old[k] == shared[k] for k in ("changed_companion", "addressed", "use_both", "tokens")),
        "protected support changed",
    )
    check(lexical["native"] == old["native"], "historical baseline changed")
    same = not old["changed_companion"]
    if same:
        check(
            all(old[k] == lexical[k] == shared[k] for k in old),
            "answers changed on identical pages",
        )
    return int(same)


def generation(old, lexical, shared):
    fixed = {"linked": 0, "single": 0}
    for a, b, c in zip(old["linked"], lexical["linked"], shared["linked"], strict=True):
        for x, y, z in zip(a["answers"], b["answers"], c["answers"], strict=True):
            fixed["linked"] += query(x, y, z)
    for a, b, c in zip(old["single"], lexical["single"], shared["single"], strict=True):
        check(a["identity"] == b["identity"] == c["identity"], "historical single-key identity")
        for k, x in a["scores"].items():
            fixed["single"] += query(x, b["scores"][k], c["scores"][k])
    link, single = s.panels(old, shared)
    return dict(
        sign="protected shared minus separate augmented",
        identical_pairs=fixed,
        linked=difference(link),
        single=difference(single),
    )


SUPPORT = (
    "fingerprint",
    "suffix",
    "use_both",
    "mass",
    "gold_mass",
    "miss_penalty",
    "touched",
    "address_supported",
    "correct_top",
    "wrong_top",
)


def text_change(old, lexical, shared):
    check(all(old[k] == shared[k] for k in SUPPORT), "protected text support changed")
    check(
        all(old[k] == lexical[k] for k in ("fingerprint", "suffix", "native_active")),
        "historical native losses changed",
    )
    same = shared["changed_companion"] == 0
    if same:
        check(
            all(old[k] == lexical[k] == shared[k] for k in old)
            and all(lexical[k] == shared[k] for k in ("native_nll", "mixed_nll", "inactive_nll")),
            "language scores changed on identical pages",
        )
    # The old observer scored 32 selected positions only. The other 224 come from
    # its paired lexical reference. Calculate the difference before normalization.
    combined = (shared["native_nll"] - lexical["native_nll"]) + (shared["delta"] - old["delta"])
    check(
        np.isfinite(combined)
        and abs(combined - (shared["mixed_nll"] - lexical["native_nll"] - old["delta"])) < 1e-7,
        "inconsistent reconstructed text difference",
    )
    return combined, int(same)


def natural(old, lexical, shared):
    draws = np.random.default_rng(language.SEED).integers(0, 64, size=(4, language.DRAWS, 64))
    table = {}
    matrices = {}
    for key in map(str, p.SIZES):
        delta, same = zip(
            *(
                text_change(a, b, c)
                for a, b, c in zip(old[key], lexical[key], shared[key], strict=True)
            ),
            strict=True,
        )
        check(len(delta) == 256, "missing historical text scores")
        d = np.array(delta).reshape(4, 64) / 256
        matrices[key] = d
        table[key] = dict(
            documents=len(delta),
            identical_pair_sequences=sum(same),
            delta=language.interval(d, draws),
            domains={
                name: language.interval(d[i : i + 1], draws[i : i + 1])
                for i, name in enumerate(language.DOMAINS)
            },
        )
    return dict(
        sign="protected shared minus separate augmented",
        lengths=table,
        short_minus_full=language.interval(matrices["4096"] - matrices["16384"], draws),
    )
