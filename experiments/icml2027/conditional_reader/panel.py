"""Exact native development layouts. Labels and role names stay in the scorer."""

import torch

from bridge_probe.conditional import ConditionalIndex
from data import check
from evaluation import development as dev, linked
from .native import generate, metrics

MODES = ("lexical", "protected")
CONDITIONS = ("original", "removed", "latest", "unrelated")
ROLES = dict(
    span=("reply",),
    related=("anchor", "reply"),
    math=("operand_one", "operand_two"),
    update=("stale", "reply"),
    original=("reply",),
    removed=(),
    latest=("stale", "reply"),
    unrelated=("reply",),
)


def ranks(pair, support):
    return {name: pair.index(page) + 1 if page in pair else 0 for name, page in support.items()}


def _row(model, predictions, count, target, support, stale=None):
    live, other = predictions
    result = dict(
        tokens=len(target),
        prefix_pages=count,
        support=support,
        same_prediction=int(
            torch.equal(live.generated[: len(target)], other.generated[: len(target)])
        ),
    )
    for name, pred in zip(MODES, predictions, strict=True):
        if name == "protected" and pred is live:
            result[name] = result["lexical"]
            continue
        result[name] = dict(
            pair=list(pred.pair),
            rank=ranks(pred.pair, support),
            score=metrics(model, pred, target, stale),
        )
    return result


@torch.inference_mode()
def score_document(model, tokens, annotations, task, seed):
    """Commit earlier clean answers exactly once, never model predictions."""
    cursor = 0
    state = None
    index = ConditionalIndex()
    rows = []
    for j, ann in enumerate(annotations):
        a, b = ann["answer"]
        check(
            cursor < a and a % 32 == 0 and 3 <= b - a <= 4 and b <= len(tokens),
            "invalid answer cut",
        )
        prefix = tokens[cursor:a]
        state = model.commit(dev._tensor(model, prefix[None]), state)
        predictions = generate(model, state, index.extend(prefix), seed + j)
        cursor = a
        # Only the scorer below this line uses support and reply labels.
        evidence = ann["evidence"]
        required = linked.required_pages(task, evidence)
        support = {k: p // 16 for k, p in zip(ROLES[task], evidence, strict=True)}
        check(required == [p for k, p in support.items() if k != "stale"], "support roles")
        stale = (
            dev._tensor(model, tokens[evidence[0] + 8 : evidence[0] + 12])
            if task == "update"
            else None
        )
        item = _row(model, predictions, index.size, dev._tensor(model, tokens[a:b]), support, stale)
        rows.append(dict(query=j, **item))
    return rows


def single_inputs(doc, d, j, n=16384):
    prefixes, labels, pos = dev.probe(doc, n, j, 4200 + d * 100 + j)
    identity = dict(
        domain=dev.DOMAINS[d], id=j, source=dev._digest(prefixes), targets=dev._digest(labels)
    )
    return identity, prefixes, labels, pos


def single_support(name, pos, count):
    # Match the frozen evaluate.probe score roles. Never passed to selection.
    return {
        "original": {"reply": pos // 16},
        "removed": {},
        "latest": {"stale": pos // 16, "reply": count - 8},
        "unrelated": {"reply": count - 16},
    }[name]


@torch.inference_mode()
def single(model, doc, d, j, n=16384):
    identity, prefixes, labels, pos = single_inputs(doc, d, j, n)
    rows = {}
    seed = 9000 + d * 20 + j
    for name, prefix, target in zip(CONDITIONS, prefixes, labels, strict=True):
        state = model.commit(dev._tensor(model, prefix[None]))
        index = ConditionalIndex().extend(prefix)
        predictions = generate(model, state, index, seed)
        support = single_support(name, pos, index.size)
        stale = dev._tensor(model, labels[0]) if name == "latest" else None
        rows[name] = _row(
            model, predictions, index.size, dev._tensor(model, target), support, stale
        )
    return dict(identity=identity, scores=rows)


def shard(model, root, rank, world):
    check(0 <= rank < world, "invalid shard")
    docs = []
    for identity, tokens, annotations in linked.documents(root, rank, world):
        seed = 210000 + linked.LANGUAGES.index(identity["domain"]) * 10000 + identity["id"] * 100
        answers = score_document(model, tokens, annotations, identity["task"], seed)
        docs.append(dict(identity, answers=answers))
    panel = dev.panel(root)
    trials = [single(model, panel[d, j], d, j) for d in range(2) for j in range(rank, 20, world)]
    return dict(rank=rank, world=world, linked=docs, single=trials)
