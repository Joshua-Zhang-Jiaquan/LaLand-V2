"""Post hoc development check for source-page offset and the order of forced pages."""

import hashlib
import json
import math

import numpy as np
import torch

from data import check
from . import development as dev, linked


VERSION = "posthoc-binding-layout-v1"
LAYOUTS = ("original", "shifted")
MODES = ("live", "forced_first", "forced_second")
METRICS = ("exact", "first", "first_nll", "causal_nll", "masked_nll")
ROUTING = ("candidate", "shortlist", "hit", "reply_first")


def layouts(doc, domain, j, *, n=16384):
    """Apply both insertions to the same intact background and already fixed query."""
    check(0 <= domain < 2 and 0 <= j < 20 and n % 128 == 0 and n <= len(doc), "probe dimensions")
    trials, answers, pos = dev.probe(doc, n, j, 4200 + domain * 100 + j)
    original, removed = trials[:2]
    k = j % 4 + 1
    payload = np.r_[original[-8:], answers[0]]
    check(
        pos % 16 == 0 and len(payload) == 12 and pos + 16 < len(removed) - 16,
        "binding must fit in a distant complete source page",
    )
    replay = removed.copy()
    replay[pos : pos + 12] = payload
    check(np.array_equal(original, replay), "primary input changed")
    shifted = removed.copy()
    shifted[pos + k : pos + k + 12] = payload
    # Offset the companion by half the admissible archive, independent of model/target.
    size = len(removed) // 16 - 1
    page = pos // 16
    companion = (page + size // 2) % size
    check(companion != page, "invalid companion")
    identity = dict(
        domain=dev.DOMAINS[domain],
        id=j,
        source=dev._digest(trials),
        shifted=dev._digest(shifted),
        background=dev._digest(removed),
        target=dev._digest(answers[0]),
        offset=k,
        page=page,
        companion=companion,
    )
    return identity, (original, shifted), answers[0]


@torch.inference_mode()
def score_case(m, doc, domain, j, observer, *, n=16384):
    identity, prefixes, answer = layouts(doc, domain, j, n=n)
    seed = 9000 + domain * 20 + j
    page, companion = identity["page"], identity["companion"]
    target = dev._tensor(m, answer)
    conditions = {}
    for label, prefix in zip(LAYOUTS, prefixes, strict=True):
        state = m.commit(dev._tensor(m, prefix[None]))
        view = observer(m)
        values = {}
        for mode, pair in zip(MODES, (None, [page, companion], [companion, page]), strict=True):
            prepared, read = linked._read(
                view, state, seed, "learned" if pair is None else mode, pair
            )
            values[mode] = linked._score(m, prepared, seed, target, None)
            if getattr(m.cfg, "copy_dim", 0):
                # Same prepared representation and reveal RNG. No extra lookup.
                values[mode + "_head_off"] = linked._score(
                    m, prepared, seed, target, None, copy=False
                )
        check(len(view.reads) == 1, "live re-read during interventions")
        trace = view.reads[0]
        selected = trace["selected"]
        conditions[label] = dict(
            candidate=int(page in trace["candidates"]),
            shortlist=int(page in trace["shortlist"]),
            hit=int(page in selected),
            reply_first=int(selected[0] == page),
            **values,
        )
    return dict(identity=identity, scores=conditions)


def evaluate(m, root, rank, world, observer):
    check(0 <= rank < world, "position rank")
    panel = dev.panel(root)
    return [
        score_case(m, panel[d, j], d, j, observer) for d in range(2) for j in range(rank, 20, world)
    ]


def verify_inputs(rows, root):
    """Optional independent readback of the original development bindings only."""
    panel = dev.panel(root)
    expected = [layouts(panel[d, j], d, j)[0] for d in range(2) for j in range(20)]
    check(expected == [r["identity"] for r in rows], "position binding digest mismatch")


def _validate(records, trials, decoder, copy):
    expected = [(d, j) for d in dev.DOMAINS[:2] for j in range(20)]
    check(
        [(r["identity"]["domain"], r["identity"]["id"]) for r in records] == expected
        and [(r["domain"], r["id"]) for r in trials] == expected,
        "position inventory",
    )
    check(decoder in ("ar", "diffusion") and type(copy) is bool, "position scoring mode")
    metrics = METRICS if decoder == "diffusion" else METRICS[:-1]
    modes = MODES + (tuple(m + "_head_off" for m in MODES) if copy else ())
    for r, primary in zip(records, trials, strict=True):
        k = r["identity"]
        check(
            k["source"] == primary["source"]
            and k["offset"] == k["id"] % 4 + 1
            and 0 <= k["page"] < 1021
            and k["companion"] == (k["page"] + 510) % 1021
            and k["shifted"] != k["background"]
            and set(r["scores"]) == set(LAYOUTS),
            "unmatched primary or companion",
        )
        for result in r["scores"].values():
            check(
                result.keys() == set(modes) | set(ROUTING)
                and all(type(result[key]) is int for key in ROUTING)
                and 0
                <= result["reply_first"]
                <= result["hit"]
                <= result["shortlist"]
                <= result["candidate"]
                <= 1,
                "invalid post hoc route",
            )
            for mode in modes:
                v = result[mode]
                check(
                    set(v) == set(metrics)
                    and all(
                        type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in v.values()
                    )
                    and v["first"] in (0, 1)
                    and v["exact"] in (0, 1),
                    "invalid post hoc score",
                )
        original = r["scores"]["original"]
        live = original["live"]
        check(
            all(
                original[key] == primary[old]
                for key, old in (
                    ("candidate", "candidate_hit"),
                    ("shortlist", "shortlist_hit"),
                    ("hit", "hit"),
                )
            )
            and all(live[key] == primary[key] for key in ("first", "exact"))
            and math.isclose(live["first_nll"], primary["nll"], abs_tol=1e-5, rel_tol=1e-6),
            "original live prediction failed primary replay",
        )
    return modes, metrics


def summarize(records, trials, decoder, copy):
    modes, metrics = _validate(records, trials, decoder, copy)
    draws = np.random.default_rng(42).integers(0, 20, (2, 10000, 20))
    index = np.arange(2)[:, None, None]

    def interval(values):
        values = np.asarray(values, dtype=np.float64).reshape(2, 20)
        means = values[index, draws].mean((0, 2))
        return dict(estimate=float(values.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist())

    out = {}
    for section, subset in (
        ("overall", records),
        (dev.DOMAINS[0], records[:20]),
        (dev.DOMAINS[1], records[20:]),
    ):
        summary = {"documents": len(subset)}
        for layout in LAYOUTS:
            group = [r["scores"][layout] for r in subset]
            values = {k: sum(r[k] for r in group) for k in ROUTING}
            for mode in modes:
                values[mode] = {
                    k: sum(r[mode][k] for r in group)
                    / (1 if k in ("first", "exact") else len(group))
                    for k in metrics
                }
                for k in ("first", "exact"):
                    values[mode][k] = int(values[mode][k])
            summary[layout] = values
        out[section] = summary

    paired = {}

    def contrast(name, left, right):
        paired[name] = {
            k: interval(
                [
                    r["scores"][left[0]][left[1]][k] - r["scores"][right[0]][right[1]][k]
                    for r in records
                ]
            )
            for k in metrics
        }

    for mode in modes:
        contrast("shifted_minus_original_" + mode, ("shifted", mode), ("original", mode))
    for label in LAYOUTS:
        contrast(label + "_second_minus_first", (label, "forced_second"), (label, "forced_first"))
        contrast(label + "_live_minus_forced_first", (label, "live"), (label, "forced_first"))
        if copy:
            contrast(
                label + "_second_minus_first_head_off",
                (label, "forced_second_head_off"),
                (label, "forced_first_head_off"),
            )
            for mode in MODES:
                contrast(
                    label + "_" + mode + "_head_off_minus_live",
                    (label, mode + "_head_off"),
                    (label, mode),
                )
    paired["shifted_minus_original_route"] = {
        k: interval([r["scores"]["shifted"][k] - r["scores"]["original"][k] for r in records])
        for k in ROUTING
    }
    keys = json.dumps([r["identity"] for r in records], sort_keys=True).encode()
    return dict(
        protocol=VERSION,
        post_hoc=True,
        span=16384,
        copy_ablation=copy,
        draws=10000,
        unit="document stratified by language",
        bindings=hashlib.sha256(keys).hexdigest(),
        paired=paired,
        **out,
    )
