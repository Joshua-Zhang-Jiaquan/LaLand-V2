"""Exploratory transfer. The packet names and source hashes are fixed in code."""

from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

from bridge_probe import training as source
from bridge_probe.conditional import ConditionalIndex
from chain_pointer.reader import Pair
from chain_pointer.receipts import STATE, fingerprint, synthetic_reader


RECIPES = (
    ("lexical", "lexical", {}),
    ("protected", "protected", {}),
    ("no_relay", "protected", {"no_relay": True}),
    ("no_age", "protected", {"no_age": True}),
    ("first_only", "first", {}),
    ("supplied", "supplied", {}),
)
VERSION = "synthetic-relay-training-1"
N = 16
WIDTH = 4


def take(prefix, selection):
    """Fetch from a clean prefix. No task, answer width or label arguments."""
    cut = len(prefix)
    a, b = selection
    source._check(
        cut % 32 == 0 and 0 <= a < cut // N - 1 and a != b and -1 <= b < cut // N - 1
    )
    pages = np.full((2, N), -1, np.int64)
    for i, p in enumerate(selection):
        if p >= 0:
            pages[i] = prefix[p * N : (p + 1) * N]
    return np.asarray(prefix[-N:], dtype=np.int64), pages, np.array([a, b], dtype=np.int64)


def positions(choice, evidence):
    return {
        "lexical": choice.lexical,
        "protected": choice.protected,
        "first": (choice.lexical[0], -1),
        "supplied": tuple(evidence) if len(evidence) == 2 else (evidence[0], -1),
    }


def queries(rows, tokens, tags):
    for i, row in enumerate(rows):
        if row["task"] == "plain":
            source._check(not row["answers"])
            continue
        index, prev = ConditionalIndex(), 0
        for j, (cut, support) in enumerate(source._labels(row, tags)):
            end = row["answers"][j][1]
            source._check(0 < end - cut <= WIDTH)
            new = tokens[i, prev:cut]
            source._check(len(new) == cut - prev and int(new.max()) < 248070)
            route = index.extend(new).compare_routes()
            source._check(route.lexical[0] == route.protected[0])
            feeds = {
                k: take(tokens[i, :cut], pair)
                for k, pair in positions(route, support).items()
            }
            truth = np.full(WIDTH, -2, np.int64)
            truth[:end-cut] = tokens[i, cut:end]
            source._check(int(truth.max()) < 248070)
            required = support[-1:] if row["task"] == "update" else support
            yield feeds, truth, row["task"], j == 0, required
            prev = cut
    if tags is not None:
        source._check(not tags)


def inputs(records, key):
    # This is the only interface from records into the frozen reader.
    values = [r[0][key] for r in records]
    return Pair(*(torch.as_tensor(np.stack(b)) for b in zip(*values, strict=True)))


@torch.inference_mode()
def predict(model, batch):
    output = {}
    for condition, key, kwargs in RECIPES:
        pair = inputs(batch, key)
        scores = model(pair, **kwargs)
        source._check(torch.isfinite(scores.address).all() and torch.isfinite(scores.fallback).all())
        top = scores.top(pair)
        source._check(top.shape == (len(batch), 32))
        output[condition] = top[:, :WIDTH].numpy().copy()
    return output


def stats(record, outputs):
    feeds, truth, task, _, required = record
    valid = truth != -2
    out = Counter(queries=1, labels=int(valid.sum()))
    for condition, key, _ in RECIPES:
        _, pages, selected = feeds[key]
        y = outputs[condition]
        ok = np.isin(truth[valid], pages)
        matched = (truth[valid] == y[valid])
        complete = set(required) <= set(selected)
        source._check(not (matched & ~ok).any())
        out[condition + "_complete"] = int(complete)
        out[condition + "_all_tokens_present"] = int(ok.all())
        out[condition + "_tokens_correct"] = int(matched.sum())
        out[condition + "_fallback_tokens"] = int((y[valid] == -1).sum())
        out[condition + "_exact"] = int(matched.all())
        out[condition + "_exact_complete"] = int(matched.all() and complete)
    for baseline in ("lexical", "no_relay", "no_age", "first_only"):
        x, y = out["protected_exact"], out[baseline + "_exact"]
        out["gain_vs_" + baseline] = int(x > y)
        out["loss_vs_" + baseline] = int(y > x)
    return out


def packet(model, stream):
    result = source._empty()
    from itertools import islice
    it = iter(stream)
    while group := list(islice(it, 256)):
        scores = predict(model, group)
        for i, record in enumerate(group):
            tag = record[2]
            counts = stats(record, {k: v[i] for k, v in scores.items()})
            result["all_queries"][tag].update(counts)
            if record[3]:
                result["first_query"][tag].update(counts)
    return result


def validate(counts, previous):
    for scope, groups in counts.items():
        for task, group in groups.items():
            control = previous[scope][task]
            source._check(group["queries"] == control["queries"])
            for mode in ("lexical", "protected"):
                source._check(group[mode + "_complete"] == control[mode + "_all_required_top2"])
            source._check(group["supplied_complete"] == group["queries"])
            for base in ("lexical", "no_relay", "no_age", "first_only"):
                source._check(
                    group["protected_exact"] - group[base + "_exact"]
                    == group["gain_vs_" + base] - group["loss_vs_" + base]
                )


def run(training_root):
    root = source._root(training_root)
    previous = json.loads(
        (Path(source.__file__).parent / "evidence/conditional-coverage.json").read_text()
    )
    manifest = [source._manifest(root, part, pin) for part, _, pin in source._RELEASES]
    labels = source._verified(root.parent / "hl-next16/raw/links.jsonl", source._LINKS)
    tags = {r["slot"]: r for r in map(json.loads, labels.splitlines())}
    source._check(len(labels.splitlines()) == len(tags) == source._LINKED)
    model = synthetic_reader()
    source._check(not model.training and not any(p.requires_grad for p in model.parameters()))
    source._check(sum(p.numel() for p in model.parameters()) == 1030)
    pooled = source._empty()
    packets = {}
    for (part, cohort, _), m in zip(source._RELEASES, manifest, strict=True):
        path = root / part
        rows = json.loads(source._verified(path / "rows.json", m["rows"]))
        source._check(
            len(rows) == source._ROWS and Counter(r["task"] for r in rows) == m["tasks"]
        )
        data = source._tokens(path / "tokens.u32", m["tokens"])
        counts = packet(model, queries(rows, data, tags if cohort == "screen" else None))
        del data
        validate(counts, previous["training_only"][cohort])
        for scope, groups in counts.items():
            for task, group in groups.items():
                pooled[scope][task].update(group)
        packets[cohort] = counts
        print("verified", cohort, file=sys.stderr, flush=True)
    validate(pooled, previous["pooled"])
    source._check(fingerprint(model) == STATE)
    return dict(
        protocol=VERSION, exploratory=True, generation=False, parameters=1030,
        weights=STATE, evaluator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        training_only=packets, pooled=pooled,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-root", required=True)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    os.umask(0o077)
    source._check(torch.get_num_threads() == 1)
    report = run(opts.training_root)
    with opts.out.open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
