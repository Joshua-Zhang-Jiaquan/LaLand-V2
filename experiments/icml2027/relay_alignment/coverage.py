"""Measure candidate usage only. No answer generation, learned weights or evaluation labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from adaptive_postings.unigram import training
from architecture.archive import Pages
from bridge_probe import training as frozen
from confirmation_training.binding import bind
from cycle_four import layout
from data import check, sha
from evaluation.long_context import digest
from revision_order.routes import PANEL
from . import VERSION, cue


def decide(pages, cuts):
    info = {}
    _, _, chosen = training.decide(pages, cuts, info)
    selected = Pages((pages,)).fetch(chosen).long()
    query = pages.index_select(1, cuts - 1).long()
    valid = (chosen >= 0)[..., None].expand_as(selected)
    check((chosen < cuts[None, :, None] - 1).all(), "unavailable posting")
    live, values = cue.relay(query, selected, valid)
    length = (values >= 0).sum(-1)
    check(
        torch.equal(values[~live], query[~live])
        and ((length[live] >= 4) & (length[live] <= 12)).all(),
        "unstable veto",
    )
    return chosen, live, values, info["redirected"]


def measures(batch):
    chosen, active, values, redirected = batch
    check((chosen >= 0).all(), "incomplete address pair")
    return Counter(
        queries=active.numel(),
        eligible=int(active.sum()),
        active_redirect=int((active & redirected).sum()),
        active_same_route=int((active & ~redirected).sum()),
        intermediate_tokens=int((values[active] >= 0).sum()),
    )


def score(rows, tokens, tags=None):
    counts = frozen._empty()
    chosen = [i for i, r in enumerate(rows) if r["task"] != "plain"]
    check(len(chosen) == frozen._LINKED, "incomplete linked rows")
    for start in range(0, len(chosen), 8):
        batch = chosen[start : start + 8]
        locations = {tuple(a for a, _ in rows[i]["answers"]) for i in batch}
        check(len(locations) == 1, "inconsistent cuts")
        cuts = next(iter(locations))
        q = torch.tensor(cuts) // 16
        pages = torch.from_numpy(tokens[batch].astype("int32")).view(len(batch), -1, 16)
        paths = decide(pages, q)
        for b, index in enumerate(batch):
            row = rows[index]
            task = row["task"]
            for j, (n, support) in enumerate(frozen._labels(row, tags)):
                check(cuts[j] == n, "misaligned query")
                item = measures(tuple(x[b : b + 1, j : j + 1] for x in paths))
                required = set(support[-1:] if task == "update" else support)
                hit = required <= set(paths[0][b, j].tolist())
                item.update(
                    all_pages=int(hit), eligible_all_pages=int(hit) * item["eligible"]
                )
                counts["all_queries"][task].update(item)
                if j == 0:
                    counts["first_query"][task].update(item)
    check(not tags, "unused tags")
    return counts


def evaluate(pilot):
    training_data = bind(frozen.replay, _score=score)(pilot)
    root = Path(__file__).parent
    reference = root.parent / "routing_review" / "evidence" / "training.json"
    check(
        sha(reference)
        == "64700db9e638adbcdbc4eadd818fec3ccf4eaa6417208d8d34cb3a79b56de870",
        "earlier evidence changed",
    )
    prior = json.loads(reference.read_text())
    for scope, values in training_data["pooled"].items():
        for task, item in values.items():
            check(
                item["all_pages"]
                == prior["pooled"][scope][task]["unigrams_deferred"]["hits"]
                and item["eligible"]
                == item["active_same_route"] + item["active_redirect"],
                "coverage changed",
            )
    check(layout.commitment(pilot, True) == PANEL, "different natural text panel")
    docs = layout._documents(pilot)
    selected, _ = layout._select(docs, layout._lengths(pilot))
    natural = {}
    proof = []
    cuts = torch.arange(1008, 1024, 2)
    for d, domain in enumerate(layout.dev.DOMAINS):
        counters = Counter()
        for i in range(0, 59, 4):
            x = torch.from_numpy(
                docs[d, selected[d][i : i + 4]].astype("int32")
            ).reshape(-1, 1024, 16)
            paths = decide(x, cuts)
            counters.update(measures(paths))
            counters.update(documents=int(paths[1].any(-1).sum()))
            proof.append([v.tolist() for v in paths])
        check(counters["queries"] == 59 * 8, "partial development panel")
        natural[domain] = counters
    return dict(
        version=VERSION,
        training=training_data,
        natural=natural,
        panel=PANEL,
        decision_digest=digest(proof),
        implementation=digest(
            [sha(Path(f)) for f in (__file__, cue.__file__, training.__file__)]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(parser.parse_args().pilot),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
