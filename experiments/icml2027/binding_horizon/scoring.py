"""Generate four replies before using any true answer to evaluate them."""

import math
from confirmation_training.binding import bind
from content_reader import panel
from data import check
from evaluation import development as dev, linked
from . import reads

ARMS = ("FF", "RF", "FR", "RR")
VISIBLE = 4096 - 32
LOSSES = ("first_nll", "causal_nll", "masked_nll")
TOL = 1e-7


def predict(model, state, seed):
    banks = reads.prepare(model, state, seed)
    check(tuple(banks) == ARMS, "missing read")
    return {
        name: (prepared, pair, linked._predict(model, prepared, seed))
        for name, (prepared, pair) in banks.items()
    }


def _score(model, seed, trial, target, stale):
    prepared, _, generated = trial

    def cached(m, bank, rng, *, copy):
        check(m is model and bank is prepared and rng == seed and copy, "changed inference call")
        return generated

    return bind(linked._score, _predict=cached)(model, prepared, seed, target, stale)


def locations(name, ident, cut):
    check(cut == 16352 and name in panel.CONDITIONS, "wrong binding condition")
    if name == "removed":
        return []
    if name in ("latest", "unrelated"):
        return [cut - (128 if name == "latest" else 256)]
    return [ident["page"] * 16 + (ident["offset"] if name == "source_shift" else 0)]


def required(task, ann):
    starts = [int(x) for x in ann["evidence"]]
    pages = linked.required_pages(task, starts)
    starts = starts[-1:] if task == "update" else starts
    check([x // 16 for x in starts] == pages and len(set(pages)) == len(pages), "linked pages")
    return starts


def check_native(score, pair, tokens, ref):
    native = ref["native"]
    check(list(pair) == ref["pair"] and tokens == ref["tokens"], "native read or answer drift")
    check(
        set(score) == set(native) and all(k in score for k in (*LOSSES, "first", "exact")),
        "changed native fields",
    )
    errors = []
    for k, value in native.items():
        if k in LOSSES:
            err = abs(value - score[k])
            check(math.isfinite(err) and err <= TOL, "native loss drift")
            errors.append(err)
        else:
            check(k in ("exact", "first", "stale") and score[k] == value, "native prediction drift")
    return max(errors)


def measured(model, trials, seed, target, stale, cut, starts, ref):
    check(
        tuple(trials) == ARMS and cut % 32 == 0 and all(0 <= s < cut - 16 for s in starts),
        "invalid exposure or query boundary",
    )
    expected = {s // 16 for s in starts}
    check(len(expected) == len(starts), "duplicate source page")
    item = dict(tokens=len(target), distances=[cut - s for s in starts], arms={})
    scores = {}
    for name, trial in trials.items():
        _, pair, _ = trial
        check(
            len(set(pair)) == 2 and all(0 <= k < cut // 16 - 1 for k in pair),
            "invalid historical read",
        )
        v = scores[name] = _score(model, seed, trial, target, stale)
        far = sum(k * 16 < cut - VISIBLE for k in pair)
        check(name[1] == "F" or far == 0, "recent search retrieved a distant page")
        row = dict(
            first=v["first"],
            exact=v["exact"],
            causal_nll=v["causal_nll"],
            selected=len(expected.intersection(pair)),
            far_slots=far,
        )
        if stale is not None:
            row["stale"] = v["stale"]
        item["arms"][name] = row
    for left, right in (("FF", "RF"), ("FR", "RR")):
        check(trials[left][1] == trials[right][1], "state changed search")
    if trials["FF"][1] == trials["FR"][1]:
        check(
            scores["FF"] == scores["FR"] and scores["RF"] == scores["RR"],
            "same bank changed the answer",
        )
    pair = trials["FF"][1]
    check_native(scores["FF"], pair, len(target), ref)
    return dict(item=item, native=scores["FF"], pair=list(pair), recent=list(trials["FR"][1]))


def document(model, info, tokens, annotations, refs):
    task = info["task"]
    seed = 210000 + 10000 * linked.LANGUAGES.index(info["domain"]) + 100 * info["id"]
    cursor = 0
    state = None
    rows = []
    for j, (ann, ref) in enumerate(zip(annotations, refs, strict=True)):
        cut, end = map(int, ann["answer"])
        check(
            cursor < cut < end <= len(tokens) and cut % 32 == 0 and end - cut in (3, 4),
            "invalid cut",
        )
        state = model.commit(dev._tensor(model, tokens[None, cursor:cut]), state)
        trials = predict(model, state, seed + j)
        starts = required(task, ann)
        stale = None
        if task == "update":
            old = ann["evidence"][0]
            stale = dev._tensor(model, tokens[old + 8 : old + 12])
        target = dev._tensor(model, tokens[cut:end])
        rows.append(measured(model, trials, seed + j, target, stale, cut, starts, ref))
        del trials
        cursor = cut
    return rows


def single(model, doc, d, j, ref):
    identity, prefixes, labels = panel.inputs(doc, d, j)
    check(identity == ref["identity"], "changed single input")
    seed = 9000 + 20 * d + j
    rows = []
    for name, visible, label in zip(panel.CONDITIONS, prefixes, labels, strict=True):
        state = model.commit(dev._tensor(model, visible[None]))
        trials = predict(model, state, seed)
        starts = locations(name, identity, len(visible))
        stale = dev._tensor(model, labels[0]) if name == "latest" else None
        target = dev._tensor(model, label)
        rows.append(
            measured(model, trials, seed, target, stale, len(visible), starts, ref["scores"][name])
        )
        del trials, state
    return rows
