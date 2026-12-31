"""Recover exact adaptive outcomes from two verified, prefix-matched answer paths."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from adaptive_postings import reader as adaptive
from architecture import lexical
from architecture.archive import Pages
from data import check
from evaluation import linked
from evaluation.long_context import digest
from one_index import development as dev, reader, training as original

from . import header
from .training import verify


def check_paths(x, pos, candidate, code):
    """Use unweighted ID lookups to reconstruct both packed and streaming selections."""
    info = {}
    base, mid, routed = original.decide(x, pos)
    native, a, final = candidate.decide(x, pos, info)
    attempt = info["attempted"]
    check(
        torch.equal(native, base)
        and torch.equal(a, mid)
        and torch.equal(final, torch.where(attempt[..., None], routed, native))
        and torch.equal((mid != routed).any(-1), info["redirected"]),
        "adaptive lookup requires an unscored path",
    )
    prior = archive = None
    prev = 0
    for j, n in enumerate(pos.tolist()):
        check(n > prev and not n % 2, "invalid cut")
        batch = x.size(0)
        step = x[:, prev:n].contiguous()
        archive = Pages.append(archive, step)
        _, prior = lexical.lookup(
            step, torch.arange(prev, n, 2), prev, prior, archive, batch, skip=True
        )
        for resolve, target in (
            (lexical.lookup, base),
            (reader.lookup, routed),
            (code.lookup, final),
        ):
            diag = {}
            path, unchanged = resolve(
                None, pos[j : j + 1], n, prior, archive, batch, diagnostics=diag
            )
            check(
                unchanged is prior and torch.equal(path[:, 0, :2], target[:, j]),
                "different segmented answer",
            )
            if resolve is not lexical.lookup:
                check(
                    torch.equal(diag["first_pass"][:, 0], mid[:, j]),
                    "different provisional pair",
                )
            if resolve is code.lookup:
                check(
                    torch.equal(diag["attempted"][:, 0], attempt[:, j]),
                    "different attempt decision",
                )
        prev = n
    return (base, mid, routed, final), attempt


def map_answer(record, addresses, attempted, required):
    """Use only a previously verified score for the selected ordered pair."""
    native, direct, routed, actual = map(tuple, addresses)
    check(
        actual == (routed if attempted else native)
        and record["reduced"] == (native != direct)
        and record["redirected"] == (direct != routed)
        and record["changed"] == (native != routed),
        "route or source flag mismatch",
    )
    for name, pages in zip(dev.METHODS, (native, direct, routed), strict=True):
        check(
            record[name]["all_pages"] == int(set(required) <= set(pages)),
            "wrong evidence flag",
        )
    variant = record["conditional" if attempted else "lexical"]
    # Use the incumbent conditional rule as the intermediate column just
    # for the bootstrap. The public output names that column explicitly.
    return dict(
        tokens=record["tokens"],
        lexical=record["lexical"],
        direct46=record["conditional"],
        conditional=variant,
        changed=native != actual,
        reduced=native != routed,
        redirected=routed != actual,
    )


def aggregate(documents, task):
    result = dev.aggregate(documents, task)
    result["changes_native_to_conditional"] = result.pop("reduced")
    result["changes_conditional_to_adaptive"] = result.pop("redirected")
    result["changes_native_to_adaptive"] = result.pop("changed")
    for k, value in result.items():
        if not isinstance(value, dict):
            continue
        result[k] = dict(
            native=value["lexical"],
            conditional=value["direct46"],
            adaptive=value["conditional"],
            conditional_over_native=value["reduction"],
            adaptive_over_conditional=value["rerank"],
            adaptive_over_native={
                name: value[name] for name in ("gain", "interval", "wins", "losses")
            },
        )
    return result


@torch.inference_mode()
def evaluate(pilot, private, receipt, expected, reports, restoration):
    from adaptive_postings.unigram import reader as code, training as candidate

    gate = verify(reports, restoration)
    check(gate["admit"], "coverage gate did not pass")
    original_docs, chain = dev.snapshot(private, receipt, False)
    source = original_docs[0]
    check(source == dev.header(source["identity"], expected), "wrong reference path")
    binding = header(
        source["identity"],
        expected,
        policy=[reader.VERSION, code.VERSION],
        files=[
            __file__,
            Path(__file__).with_name("training.py"),
            *[
                p
                for folder in (
                    Path(adaptive.__file__).parent,
                    Path(code.__file__).parent,
                )
                for p in sorted(folder.glob("*.py"))
            ],
        ],
    )
    inputs = list(linked.documents(pilot, 0, 1))
    check(
        len(inputs) == 32
        and linked._commitment([r for r, _, _ in inputs]) == linked.BINDINGS,
        "different development commitments",
    )
    docs = []
    counts = {t: Counter() for t in linked.TASKS}
    for (meta, tokens, annotations), document in zip(
        inputs, original_docs[1:], strict=True
    ):
        dev.validate(document, meta, annotations)
        cuts = torch.tensor(
            [row["answer"][0] // 16 for row in annotations], dtype=torch.long
        )
        x = torch.from_numpy(tokens.astype("int32")).view(1, -1, 16)
        choices, attempts = check_paths(x, cuts, candidate, code)
        pages = torch.stack(choices, dim=2)[0].tolist()
        task = meta["task"]
        rows = []
        for stats, ann, pairs, attempt in zip(
            document["scores"], annotations, pages, attempts[0].tolist(), strict=True
        ):
            required = linked.required_pages(task, ann["evidence"])
            rows.append(map_answer(stats, pairs, attempt, required))
            counts[task].update(
                dict(
                    attempted=int(attempt),
                    restored=int(not attempt and pairs[0] != pairs[1]),
                    redirected=int(pairs[1] != pairs[2]),
                    bypassed=int(not attempt),
                    failed=int(attempt and pairs[1] == pairs[2]),
                )
            )
        mapped = dict(meta=meta, scores=rows)
        dev.validate(mapped, meta, annotations)
        docs.append(mapped)
    outcomes = {
        t: dict(**aggregate(docs, t), routing=dict(counts[t])) for t in linked.TASKS
    }
    check(sum(r["tokens"] for r in outcomes.values()) == 1999, "missing answers")
    return dict(
        binding=binding,
        split="development",
        source_receipt=chain.hexdigest(),
        coverage=digest(gate),
        tasks=outcomes,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "private"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("receipt", "expected", "restoration"):
        cli.add_argument("--" + name, required=True)
    cli.add_argument("--reports", nargs=3, type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(cli.parse_args())),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
