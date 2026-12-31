"""Account for verbatim spans after scoring. Freeze postings without freezing queries."""

import json
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from donor_65.members import read, sha
from suffix_cache.engine import collect, score, check, N
from suffix_transfer import run as tx

WIDTHS = (8, 16, 32, 64, 256)
PLAN = "ca238d9b59e07200b93dc888e838d67a04cb2641bb90ddf99bfc24c27cb72e44"
ORIGINAL = "9b4f8c8b530a7cfef2fa0519fd7244d8b7410209cb87566df7e9e87b068bc4a8"
HERE = Path(__file__).resolve().parent


def postings(prefix):
    """Start positions of every complete four-ID key in the fixed history."""
    result = defaultdict(list)
    for start in range(len(prefix) - 3):
        result[prefix[start : start + 4]].append(start)
    return result


def labels(ids, starts):
    """Outcome annotation only. Neither forecast path can read this annotation."""
    end = len(ids) - N
    valid = np.zeros((len(WIDTHS), N), dtype=bool)
    for i in range(N - WIDTHS[0] + 1):
        t = end + i
        locations = starts.get(ids[t : t + 4], ())
        for k, n in enumerate(WIDTHS):
            if t + n > len(ids):
                break
            source = ids[t : t + n]
            if not any(s + n <= end and ids[s : s + n] == source for s in locations):
                break
            valid[k, i : i + n] = True
    check(not np.any(valid[1:] & ~valid[:-1]), "non-nested spans")
    return valid


def frozen(ids, starts):
    """At t use only IDs before t for the query and before end for postings."""
    end = len(ids) - N
    rows = []
    for t in range(end, len(ids)):
        row = []
        for start in reversed(starts.get(ids[t - 4 : t], ())):
            s = start + 4
            if s >= end:
                continue
            m = 4
            while m < min(s, 16) and ids[t - m - 1] == ids[s - m - 1]:
                m += 1
            row.append((s, ids[s], m))
            if len(row) == 4:
                break
        rows.append(tuple(row))
    return rows


def concentration(values):
    check(values.shape == (tx.DOCS,) and np.isfinite(values).all(), "document shape")
    order = np.argsort(-values, kind="stable")
    included = np.ones(tx.DOCS, dtype=bool)
    included[order[:10]] = False
    kept = values.reshape(4, 59)
    sizes = included.reshape(4, 59)
    groups = [float(x[k].mean()) for x, k in zip(kept, sizes, strict=True)]
    return dict(
        share=(
            None
            if abs(values.sum()) < 1e-12
            else float(values[~included].sum() / values.sum())
        ),
        after_excluding_top_ten=float(np.mean(groups)),
        counts=[int(v) for v in sizes.sum(1)],
    )


def reduce(gain, restricted, mask, reference):
    check(
        gain.shape == restricted.shape == (tx.DOCS, N)
        and mask.shape == (tx.DOCS, len(WIDTHS), N)
        and mask.dtype == np.bool_,
        "panels",
    )
    contrasts = dict(
        gain=gain.mean(1),
        frozen_gain=restricted.mean(1),
        frozen_minus_online=(gain - restricted).mean(1),
    )
    coverage = {}
    for k, width in enumerate(WIDTHS):
        x = mask[:, k]
        tag = str(width)
        inside = np.where(x, gain, 0.0)
        outside = np.where(x, 0.0, gain)
        contrasts[f"marked_{tag}"] = inside.mean(1)
        contrasts[f"remaining_{tag}"] = outside.mean(1)
        check(
            np.allclose(
                contrasts[f"marked_{tag}"] + contrasts[f"remaining_{tag}"],
                contrasts["gain"],
                atol=1e-12,
                rtol=0,
            ),
            "signed contribution sum",
        )
        coverage[tag] = dict(
            targets=int(x.sum()),
            documents=int(x.any(axis=1).sum()),
            fraction=float(x.mean()),
            marked_mean=float(gain[x].mean()) if x.any() else None,
            other_mean=float(gain[~x].mean()) if (~x).any() else None,
            domains=dict(
                zip(tx.DOMAINS, x.reshape(4, -1).mean(1).tolist(), strict=True)
            ),
        )
    result = tx.summarize(contrasts)
    for field in (
        "mean",
        "ci95",
        "by_domain",
        "median",
        "positive",
        "negative",
        "ties",
        "omit_one_document",
    ):
        a, b = reference[field], result["gain"][field]
        if type(a) is dict:
            check(a.keys() == b.keys(), "different domains")
            a, b = [a[k] for k in tx.DOMAINS], [b[k] for k in tx.DOMAINS]
        check(np.allclose(a, b, atol=1e-12, rtol=0), f"unreconciled gain on {field}")
    return dict(
        coverage=coverage,
        estimates=result,
        concentration=concentration(contrasts["gain"]),
    )


def run(root, pilot, archive):
    torch.set_num_threads(1)
    check(
        sha(HERE / "DESIGN.md") == PLAN
        and all(
            sha(HERE.parent / "suffix_cache" / k) == v for k, v in tx.SOURCE.items()
        ),
        "wrong protocol",
    )
    prior = read(HERE.parent / "suffix_transfer/paired-8834.json", ORIGINAL)
    check(sha(Path(tx.__file__)) == prior["analysis"], "changed scoring code")
    inputs = {k: tx.restore(root, pilot, archive, k) for k in tx.PUBLIC}
    docs = inputs["F2"][0]
    check(
        np.array_equal(docs, inputs["F1"][0]) and docs.shape == (tx.DOCS, 16384),
        "alignment",
    )
    forecasts = {k: [] for k in tx.PUBLIC}
    marks = []
    changed = 0
    for i, x in enumerate(docs):
        a = tuple(x.tolist())
        pre = postings(a[:-N])
        locked = frozen(a, pre)
        current = collect(x)
        check(current[0] == locked[0], "start mismatch")
        for full, static in zip(current, locked, strict=True):
            if all(s < len(a) - N for s, _, _ in full):
                check(static == full, "unchanged candidates mismatch")
            changed += int(static != full)
        for arm in inputs:
            base = inputs[arm][1][i]
            rows = [score(base, x[-N:], subset)[0][2] for subset in (current, locked)]
            check(rows[0][0] == rows[1][0], "changed first likelihood")
            forecasts[arm].append(base - np.stack(rows))
        marks.append(labels(a, pre))
    output = {}
    masks = np.stack(marks)
    for arm, values in forecasts.items():
        output[arm] = reduce(
            *np.stack(values, axis=1), masks, prior["readers"][arm]["gain"]
        )
    return dict(
        version=1,
        split="development",
        posthoc=True,
        step=8834,
        seed=42,
        draws=10000,
        prior=ORIGINAL,
        plan=PLAN,
        code=sha(Path(__file__)),
        targets=N * tx.DOCS,
        docs=tx.DOCS,
        changed=changed,
        readers=output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "archive"):
        p.add_argument("--" + k, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), allow_nan=False, sort_keys=True, indent=2
        )
    )
