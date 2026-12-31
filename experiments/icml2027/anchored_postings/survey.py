"""Measure coverage and address changes under the frozen continuation-first proposal."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from adaptive_postings.unigram import training as prior
from bridge_probe import training as frozen
from confirmation_training.binding import bind
from cycle_four import layout
from data import check, sha
from evaluation import linked
from evaluation.long_context import digest
from relay_alignment import coverage
from relay_alignment.natural import COVERAGE
from relay_transfer import panel

from . import VERSION, decide

alternative = bind(coverage.decide, training=SimpleNamespace(decide=decide))


def paired(pages, cuts):
    a = coverage.decide(pages, cuts)
    b = alternative(pages, cuts)
    check(torch.equal(a[0][..., 0], b[0][..., 0]), "first selection changed")
    for ids, _, _, _ in (a, b):
        check((ids >= 0).all() and (ids[..., 0] != ids[..., 1]).all(), "not two pages")
    return a, b


def stats(a, b, support):
    changes = Counter(
        queries=1, changed=int(a[0] != b[0]), activation_changed=int(a[1] != b[1])
    )
    for k, t in (("prior", a), ("probe", b)):
        hit = set(support) <= set(t[0])
        changes.update(
            {
                k + "_hits": int(hit),
                k + "_active": int(t[1]),
                k + "_active_hits": int(hit and t[1]),
                k + "_redirect": int(t[3]),
            }
        )
    old, new = (changes[k + "_hits"] for k in ("prior", "probe"))
    changes.update(rescued=int(new > old), regressed=int(new < old))
    return changes


def flatten(t):
    return [
        [tuple(o) for o in zip(*part, strict=True)]
        for part in zip(*(z.tolist() for z in t), strict=True)
    ]


def training_score(rows, tokens, tags=None):
    output = frozen._empty()
    group = [i for i, r in enumerate(rows) if r["task"] != "plain"]
    check(len(group) == frozen._LINKED, "wrong cohort")
    for start in range(0, len(group), 8):
        batch = group[start : start + 8]
        locs = {tuple(a for a, _ in rows[i]["answers"]) for i in batch}
        check(len(locs) == 1, "cut mismatch")
        pos = next(iter(locs))
        x = torch.from_numpy(tokens[batch].astype("int32")).reshape(len(batch), -1, 16)
        a, b = map(flatten, paired(x, torch.tensor(pos) // 16))
        for index, first, second in zip(batch, a, b, strict=True):
            task = rows[index]["task"]
            labels = frozen._labels(rows[index], tags)
            for j, ((n, required), r, s) in enumerate(
                zip(labels, first, second, strict=True)
            ):
                check(n == pos[j], "wrong query")
                item = stats(r, s, required[-1:] if task == "update" else required)
                output["all_queries"][task].update(item)
                if not j:
                    output["first_query"][task].update(item)
    check(not tags, "unused tags")
    return output


def development(pilot):
    rows = list(linked.documents(pilot, 0, 1))
    check(
        linked._commitment([m for m, _, _ in rows]) == linked.BINDINGS,
        "wrong linked population",
    )
    out = {k: Counter() for k in linked.TASKS}
    for meta, doc, annotations in rows:
        x = torch.from_numpy(doc.astype("int32")).reshape(1, -1, 16)
        cuts = torch.tensor([a["answer"][0] for a in annotations]) // 16
        a, b = map(flatten, paired(x, cuts))
        task = meta["task"]
        for r, s, ann in zip(a[0], b[0], annotations, strict=True):
            need = linked.required_pages(task, ann["evidence"])
            out[task].update(stats(r, s, need))
    check(all(v["queries"] == 128 for v in out.values()), "partial study")
    return out


def natural(pilot, reference):
    check(layout.commitment(pilot, True) == reference["panel"], "different text")
    docs = layout._documents(pilot)
    indices, _ = layout._select(docs, layout._lengths(pilot))
    proof = []
    proposed = []
    result = {}
    for d, domain in enumerate(layout.dev.DOMAINS):
        stats_ = Counter()
        for i in range(0, 59, 4):
            batch = docs[d, indices[d][i : i + 4]]
            x = torch.from_numpy(batch.astype("int32")).reshape(-1, 1024, 16)
            a, b = paired(x, torch.arange(1008, 1024, 2))
            proof.append([v.tolist() for v in a])
            proposed.append([v.tolist() for v in b])
            changed = (a[0] != b[0]).any(-1)
            stats_.update(
                blocks=changed.numel(),
                changed=int(changed.sum()),
                affected_documents=int(changed.any(-1).sum()),
                prior_active=int(a[1].sum()),
                probe_active=int(b[1].sum()),
                different_cue=int((a[2] != b[2]).any(-1).sum()),
            )
        check(
            stats_["blocks"] == 472
            and stats_["prior_active"] == reference["natural"][domain]["eligible"],
            "incomplete activation check",
        )
        result[domain] = stats_
    check(digest(proof) == reference["decision_digest"], "prior policy changed")
    return dict(domains=result, prior=digest(proof), probe=digest(proposed))


def select(prefix):
    # Each call is stateless and receives a single, complete prefix only.
    x = torch.from_numpy(prefix.copy()).view(1, -1, 16)
    cuts = torch.tensor([x.shape[1]])
    return tuple(flatten(y)[0][0] for y in paired(x, cuts))


def layout_transfer():
    identity = panel.registered()
    frozen_rows = [select(prefix) for prefix, _ in panel.cases()]
    groups = {}
    main = {}
    cells = {}
    for (a, b), (_, label) in zip(frozen_rows, panel.cases(), strict=True):
        name = label.condition
        item = Counter(queries=1, changed=int(a[0] != b[0]))
        for k, r in (("prior", a), ("probe", b)):
            item.update(
                {
                    k + "_active": int(r[1]),
                    k + "_foils": int(label.foil_page in r[0]),
                    k + "_conflict": int(label.conflict_page in r[0]),
                }
            )
            if label.required:
                hit = set(label.required) <= set(r[0])
                item.update(
                    {
                        k + "_hits": int(hit),
                        k + "_ordered": int(tuple(r[0]) == label.required),
                        k + "_active_hits": int(hit and r[1]),
                    }
                )
        groups.setdefault(name, Counter()).update(item)
        if name == "main":
            main.setdefault(str(label.stratum), Counter()).update(item)
            cells[(label.family, label.q, label.x)] = item
    check(len(frozen_rows) == 240 and len(cells) == 128, "missing crossover")
    cross = Counter()
    for f in range(32):
        for q in range(2):
            hits = [
                all(cells[(f, q, x)][k + "_hits"] for x in range(2))
                for k in ("prior", "probe")
            ]
            cross.update(
                keys=1,
                prior=int(hits[0]),
                probe=int(hits[1]),
                better=int(hits[1] and not hits[0]),
                worse=int(hits[0] and not hits[1]),
            )
    return dict(
        panel=identity,
        decisions=digest(frozen_rows),
        by_condition=groups,
        strata=main,
        crossed=cross,
    )


@torch.inference_mode()
def assess(pilot):
    here = Path(__file__).parent
    path = here.parent / "relay_alignment/evidence/coverage.json"
    check(sha(path) == COVERAGE, "different control evidence")
    reference = json.loads(path.read_text())
    tests = layout_transfer()
    training = bind(frozen.replay, _score=training_score)(pilot)
    for cohort, packets in training["training_only"].items():
        for scope, group in packets.items():
            for task, counts in group.items():
                control = reference["training"]["training_only"][cohort][scope][task]
                check(
                    counts["prior_hits"] == control["all_pages"]
                    and counts["prior_active"] == control["eligible"]
                    and counts["prior_active_hits"] == control["eligible_all_pages"]
                    and counts["probe_hits"] - counts["prior_hits"]
                    == counts["rescued"] - counts["regressed"],
                    "changed control counts",
                )
    controls = natural(pilot, reference)
    linked_data = development(pilot)
    ok = all(
        v["probe_hits"] >= v["prior_hits"]
        for v in training["pooled"]["all_queries"].values()
    )
    gained = tests["crossed"]["probe"] > tests["crossed"]["prior"]
    report = dict(
        pass_training=ok, improved_crossover=gained, eligible_neural=ok and gained
    )
    implementation = digest(
        [
            sha(f)
            for f in [
                here / "DESIGN.md",
                here / "__init__.py",
                Path(__file__),
                Path(coverage.__file__),
                Path(panel.__file__),
                Path(prior.__file__),
                Path(prior.__file__).parent / "lookup.py",
                Path(prior.__file__).parent.parent / "lookup.py",
                Path(prior.__file__).parent.parent / "training.py",
                Path(frozen.__file__),
            ]
        ]
    )
    return dict(
        version=VERSION,
        implementation=implementation,
        reference=COVERAGE,
        synthetic=tests,
        training=training,
        ordinary=controls,
        linked=linked_data,
        decision=report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            assess(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
