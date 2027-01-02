"""Choose from the prompt once, then keep a two-way belief until the suffix ends."""

from math import log

import numpy as np

from calibrated_cache import State
from interrupted.index import Index, merge, scan as postings, shift
from interrupted.mix import Trust
from interrupted.observe import PAGES, START, WIDTH
from interrupted.product import product
from interrupted.report import LEVELS as PARENT
from ordinary_backoff.score import lists
from short_report_262 import near, require

from .report import LEVELS
from .select import Synopsis, scan


def route(pages, prompt, mode="weighted"):
    """Address selection has neither the true page label nor the scored suffix."""
    table = Synopsis(pages)
    j = table.choose(prompt, mode)
    require(j is None or type(j) is int and 0 <= j < PAGES and pages[j] is not None,
            "invalid page")
    remap = tuple(reversed(pages))
    require(j == scan(pages, prompt, mode)
            and Synopsis(remap).choose(prompt, mode) == (None if j is None else PAGES-1-j),
            "address mismatch")
    require(table.nbytes == 992510, "unexpected storage")
    return j


def read(page, local, ids, native, recent, rotate=False):
    """Independent no-join trajectory. Never process any unselected opening here."""
    if page is None:
        return np.repeat(recent[None, :], 3, axis=0), 0, (0., 0., 0.)
    ix = Index(page)
    state, selected = State(), State()
    active, fixed = Trust.start(1), Trust.start(1, "fixed")
    scores = np.empty((3, 256), np.float64)
    for i, segment in enumerate(local):
        p = 3840+i
        query = ids[p-16:p]
        row = ix.lookup(query)
        require(row == postings(page, query), "wrong selected postings")
        if rotate:
            row = ix.rotate(row)
        tail = shift(segment, PAGES*WIDTH)
        pooled = merge((row, tail))
        first = state.predict(*tail, START+i)
        second = selected.predict(*pooled, START+i)
        a, b = active.predict((first, second)), fixed.predict((first, second))
        y, nll = int(ids[p]), float(native[i])
        scores[0, i], scores[2, i] = a.loss(y, nll), b.loss(y, nll)
        observed, state = first.observe(y, nll)
        other, selected = second.observe(y, nll)
        require(observed == recent[i], "different recent forecast")
        scores[1, i] = other
        active, fixed = active.observe((observed, other)), fixed.observe((observed, other))
    require(active.step == fixed.step == state.step == selected.step == 256, "truncated suffix")
    terms = np.column_stack((recent, scores[1]))
    errors = np.maximum(product(terms, scores[0], "posterior"), product(terms, scores[2], "fixed"))
    return scores, ix.nbytes, errors


def episode(openings, ids, native, recent, parent):
    require(len(openings) == PAGES+1 and ids.shape == (4096,)
            and native.shape == recent.shape == (256,), "bad episode")
    pages, mate = openings[:PAGES], openings[-1]
    prompt = ids[:3840].copy()
    prompt.setflags(write=False)
    chosen = route(pages, prompt)
    plain = route(pages, prompt, "flat")
    removed = (None, *pages[1:])
    exchange = (mate, *pages[1:])
    blank = route(removed, prompt)
    swap = route(exchange, prompt)
    wrong = None if chosen is None else (chosen+11) % PAGES
    local = tuple(zip(*lists(ids), strict=True))
    # Share only identical trajectories. Changing the opening under the
    # same address, or rotating its successors, needs a fresh state.
    cache = {}

    def retrieve(bank, j, rotate=False):
        page = bank[j] if j is not None else None
        key = (id(page), rotate)
        if key not in cache:
            cache[key] = read(page, local, ids, native, recent, rotate=rotate)
        return cache[key]

    previous = dict(zip(PARENT, parent["means"], strict=True))
    require(native.mean() == previous["native"] and recent.mean() == previous["recent"],
            "different parent")
    (primary, selected, fixed), nbytes, _ = retrieve(pages, chosen)
    if chosen == 0:
        require(selected.mean() == previous["alone"], "wrong assigned page")
    controls = dict(removed=retrieve(removed, blank), exchange=retrieve(exchange, swap),
                    rotate=retrieve(pages, chosen, chosen == 0), wrong=retrieve(pages, wrong),
                    flat=retrieve(pages, plain))
    means = {k: previous[k] for k in ("recent", "posterior", "global", "alone", "native")}
    means.update({k: r[0][0].mean() for k, r in controls.items()})
    means.update(prompt=primary.mean(), selected=selected.mean(), fixed=fixed.mean())
    require(set(means) == set(LEVELS) and
            (chosen == 0 or near(means["rotate"], means["prompt"])), "control mismatch")
    excess = np.cumsum(primary[None, :] - np.stack([recent, selected]), axis=1)
    require(float(excess.max()) <= log(2.)+2.e-9, "budget")
    return dict(means=np.array([means[k] for k in LEVELS]), choices=(chosen, plain, blank, swap),
                unique=int(np.unique(prompt).size), nbytes=nbytes,
                errors=np.max([r[2] for r in cache.values()], axis=0),
                excess=float(max(0., excess.max())))


def aggregate(rows):
    require(len(rows) == 240, "wrong recipient count")
    out = {}
    for j, k in enumerate(("prompt", "flat", "removed", "exchange")):
        choices = [r["choices"][j] for r in rows]
        out[k] = dict(first=choices.count(0), abstained=choices.count(None),
                      filler=sum(i not in (0, None) for i in choices))
    prefix, step, bound = np.max([r["errors"] for r in rows], axis=0).tolist()
    return dict(choices=out, prefix_error=prefix, step_error=step, envelope_error=bound,
                maximum_excess=max(r["excess"] for r in rows),
                distinct_mask_probes=sum(r["unique"] for r in rows),
                maximum_selected_bytes=max(r["nbytes"] for r in rows),
                total_selected_bytes=sum(r["nbytes"] for r in rows),
                earlier_lookups=(240-out["prompt"]["abstained"])*256)
