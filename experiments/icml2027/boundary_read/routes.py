"""One prefix-only route decision, followed by separately labelled oracle interventions."""

from query_coverage import search
from query_multiprobe import lookup
from query_replay.binding import require

ARMS = ("native", "exact", "singles", "cube", "full", "evidence", "wrong")
LIVE = ARMS[:5]
POOL = 1019


def validate(pair, bound=POOL):
    require(
        type(pair) is tuple
        and len(pair) == 2
        and all(type(p) is int and 0 <= p < bound for p in pair)
        and pair[0] != pair[1],
        "Expected two distinct legal pages",
    )
    return pair


def rank(table, planes, visible, native):
    """No placement indices, labels or answer IDs are inputs. Return five ordered pairs."""
    import torch

    require(
        visible.ndim == 1
        and visible.numel() == 16352
        and visible.device.type == "cpu"
        and visible.dtype == torch.long
        and not torch.is_grad_enabled(),
        "Expected one complete visible prefix",
    )
    early, indices, pages, _ = lookup._first(table, planes, visible[:-32])
    require(
        len(pages) == POOL + 1 and early["exact"].ranked[:2] == validate(native),
        "Native decision does not match opening lookup",
    )
    query = lookup._means(table, visible[-16:])[0]
    common = lookup._snapshot(indices, pages[:-1], query, planes)

    # Check all bounded decisions against an independently reconstructed legal ordering.
    # These exhaustive scores are never used to expand a bounded posting list.
    ref = search.search(table, planes, torch.cat((visible[:-48], visible[-16:])), first=False)
    require(
        len(ref.exhaustive) == POOL and common["exact"].ranked == ref.ranked,
        "Unmatched common-pool reference",
    )
    pairs = {"native": native}
    for name in LIVE[1:-1]:
        read = common[name]
        ids = set(read.ranked)
        require(
            2 <= len(ids) <= 64
            and read.entries <= 64
            and tuple(i for i in ref.exhaustive if i in ids) == read.ranked,
            "Posting limit or ranking mismatch",
        )
        pairs[name] = validate(read.ranked[:2])
    pairs["full"] = validate(ref.exhaustive[:2])
    return pairs


def oracles(native, target):
    """Privileged interventions. A known location contributes only to these last two pairs."""
    validate(native)
    require(type(target) is int and 0 <= target < POOL, "Invalid evidence address")
    other = (target + 17) % POOL
    forbidden = {target, other}
    companion = next((i for i in native if i not in forbidden), None)
    if companion is None:
        companion = next(i for i in reversed(range(POOL)) if i not in forbidden)
    return dict(evidence=(target, companion), wrong=(other, companion))


def decide(model, prompt):
    """Share the first 16,351 positions and capture every deployable choice before grading."""
    import torch
    from .kernel import native_pair

    require(
        not torch.is_grad_enabled()
        and prompt.shape == (16352,)
        and prompt.dtype == torch.long
        and prompt.device.type == "cpu"
        and 0 <= int(prompt.min())
        and int(prompt.max()) < model.cfg.text_vocab,
        "Expected reviewed text prefix",
    )
    state = model.commit(prompt[None, :-1])
    require(state.length == 16351, "Wrong control frontier")
    pairs = rank(model.table.weight, model.hash_planes, prompt, native_pair(state))
    return state, pairs


def generate(model, prompt, target, seed):
    """Only the two diagnostic branches use the annotated address. Decode all before scoring."""
    import torch
    from .kernel import decode, fork, native_pair

    state, pairs = decide(model, prompt)
    require(tuple(pairs) == LIVE, "Missing prefix-only choice")
    pairs.update(oracles(pairs["native"], target))
    last = prompt[None, -1:]
    results = {}
    for arm in ARMS:
        after = fork(model, state, last, pairs[arm])
        ids, logits = decode(model, after, seed=seed)
        require(
            native_pair(state) == pairs["native"]
            and int(logits.argmax()) == int(ids[0])
            and bool(torch.isfinite(logits).all()),
            "Changed source or invalid prediction",
        )
        results[arm] = (pairs[arm], ids, logits)
        del after
    return results
