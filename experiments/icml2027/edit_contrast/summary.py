"""Match all twelve frozen CPU fits before reducing to case-free, descriptive counts."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from equality_probe import binding, design, statistics as stats
from equality_probe.summary import _finite, _mean, _sha, need
from page_comparison import summary as pages

VERSION = "edit-contrast-v1"
DESIGN = "d4abbdae38f4d1d10cd62fc316ba8a6c32898747c8800ecc173c9b5fbd7a03db"
READERS = ("P2 Product", "P1 Product", "P2 plain", "P1 plain")
LOSSES = ("CE", "Unit", "Scaled")
FITS = tuple(f"{reader} {loss}" for reader in READERS for loss in LOSSES)
RULES = ("greedy", "strict")


def modes(fit, four):
    arm, reader, loss = fit.split()
    out = ("intact", "no_memory") if four else design.modes(arm)
    if reader == "Product":
        out += ("residual_off",)
    if four and arm == "P2" and (reader == "Product" or loss != "CE"):
        out += ("no_feedback",)
    return out


def comparisons(four):
    """Vary loss, transition count or reader one at a time, then remove one pathway."""
    for reader in READERS:
        for a, b in (("Scaled", "CE"), ("Scaled", "Unit"), ("Unit", "CE")):
            yield (f"{reader} {a}", "intact"), (f"{reader} {b}", "intact")
    for loss in LOSSES:
        for kind in ("plain", "Product"):
            yield (f"P2 {kind} {loss}", "intact"), (f"P1 {kind} {loss}", "intact")
        for arm in pages.ARMS:
            yield (f"{arm} Product {loss}", "intact"), (f"{arm} plain {loss}", "intact")
    for fit in FITS:
        for mode in modes(fit, four)[1:]:
            yield (fit, "intact"), (fit, mode)


def _normalize(raw):
    """Recognize exactly the two historical CE schemas and the registered new schema."""
    need(type(raw) is dict and raw.get("arm") in pages.ARMS)
    need(type(raw.get("training")) is dict and type(raw.get("binding")) is dict)
    item = dict(raw)
    if "variant" in item:
        need(item.pop("design", None) == DESIGN and "operation" not in item and "extra" in item)
        reader, variant = item.pop("reader", None), item.pop("variant")
        need(reader in ("plain", "product") and variant in ("unit", "scaled"))
        item["operation"] = reader
        loss = variant.title()
    else:
        loss = "CE"
        if "operation" in item:
            need(item["operation"] == "product" and "extra" in item)
        else:
            need("extra" not in item)
            item.update(operation="plain", extra=[])
    reader = "Product" if item["operation"] == "product" else "plain"
    return f'{item["arm"]} {reader} {loss}', item


def _training(fit, item, pin, ref):
    """Keep CE separate from the weighted objective. Account for FP32 rounding."""
    raw = item["training"]
    added = not fit.endswith(" CE")
    keys = {"losses", "norms", "misses"} | ({"contrast", "total"} if added else set())
    need(set(raw) == keys)
    base = {k: raw[k] for k in ("losses", "norms", "misses")}
    result = pages._training(dict(item, training=base), pin, ref)
    scaled = fit.endswith(" Scaled")
    if added:
        need(all(type(raw[k]) is list and len(raw[k]) == design.UPDATES
                 for k in ("contrast", "total")))
        fields = {"ce", "auxiliary", "signed", "spread", "temperature"}
        for log, ce, total in zip(raw["contrast"], raw["losses"], raw["total"], strict=True):
            need(type(log) is dict and set(log) == fields and all(_finite(x) for x in log.values())
                 and log["ce"] == ce and log["auxiliary"] >= 0 and log["spread"] >= 0
                 and _finite(total) and total >= 0)
            if scaled and log["spread"] < 0.001:
                need(isclose(log["temperature"], 0.001, rel_tol=6e-8))
            else:
                need(log["temperature"] == (log["spread"] if scaled else 1.))
            need(isclose(total, ce + 0.1 * log["auxiliary"], rel_tol=2e-7))
    result["blocks"] = []
    for j, ce in enumerate(result.pop("mean_nll_32")):
        part = slice(32*j, 32*(j+1))
        block = dict(ce=ce, clipped=sum(x > 1 for x in raw["norms"][part]))
        if added:
            logs = raw["contrast"][part]
            block.update({k: _mean([x[k] for x in logs])
                          for k in ("auxiliary", "spread", "signed", "temperature")})
            block["total"] = _mean(raw["total"][part])
            if scaled:
                block["floored"] = sum(x["spread"] < 0.001 for x in logs)
        result["blocks"].append(block)
    return result


def _ordered(fit, item, ordinary, questions, hits):
    """Match raw rows to the exact stream order without manufacturing missing controls."""
    arm = item["arm"]
    two = [(n, m, h, dict(arm=arm, family=i, length=n))
           for n, i, h in ordinary for m in design.modes(arm)]
    four = [(0, m, h, dict(layout=i, query=j))
            for i, j, h in questions for m in ("intact", "no_memory")]
    extra = []
    if "residual_off" in modes(fit, True):
        extra.extend((n, "residual_off", h, {}) for n, _, h in ordinary)
        extra.extend((0, "residual_off", h, {}) for _, _, h in questions)
    if "no_feedback" in modes(fit, True):
        extra.extend((0, "no_feedback", h, {}) for _, _, h in questions)
    groups = defaultdict(list)
    streams = ((item["records"], two), (item["binding"]["rows"], four), (item["extra"], extra))
    for rows, spec in streams:
        need(type(rows) is list)
        for r, (n, m, h, coords) in zip(rows, spec, strict=True):
            # The Product helper restores the residual before disabling feedback.
            logged = "intact" if m == "residual_off" else m
            need(type(r) is dict and r.keys() == pages.FIELDS | coords.keys()
                 and r["mode"] == logged and r["digest"] == h
                 and all(type(r[k]) is type(v) and r[k] == v for k, v in coords.items()))
            result = stats._quartet(r)
            for g, margin in zip(r["greedy"], r["margin"], strict=True):
                need(g < 96 and (g != 91 or margin > 0) and (g != 90 or margin <= 0))
            if m in ("no_memory", "no_sparse"):
                need(not any(r["hits"]))
            else:
                need(hits.setdefault(h, r["hits"]) == r["hits"])
            groups[n, m].append(result if n else r)
    return groups


def _ordinary(rows, intact):
    columns = tuple(zip(*rows, strict=True))
    x = stats._describe(columns, intact)
    score = dict(correct=x["greedy_correct"], nll=x["nll"], signed_margin=x["signed_margin"],
                 hits=x["hit_rows"], greedy=x["greedy_families"], strict=x["strict_families"])
    return score, dict(greedy=columns[2], strict=columns[3])


def _layouts(rows, panels, intact):
    score, flags = pages._layouts(rows, panels, intact)
    for k, field in pages.LAYOUT_METRICS.items():
        score[k] = score.pop(field)
    return score, flags


def _pair(left, right):
    a, x = left
    b, y = right
    fields = ("correct", "nll", "signed_margin", "fixed_queries", "fixed_archives")
    return dict(delta={k: a[k] - b[k] for k in fields if k in a},
                **{k: pages._paired(x[k], y[k]) for k in RULES})


def _panel(cells, four):
    scores = {fit: {m: cells[fit, m][0] for m in modes(fit, four)} for fit in FITS}
    contrasts = {pages.name(a, b): _pair(cells[a], cells[b]) for a, b in comparisons(four)}
    out = dict(scores=scores, contrasts=contrasts)
    if four:
        out["questions"] = {}
        for reader in READERS:
            answers = {}
            for k in RULES:
                ce, unit, scaled = (cells[f"{reader} {loss}", "intact"][1][k] for loss in LOSSES)
                answers[k] = dict(
                    more_than_both=sum(scaled) > max(sum(ce), sum(unit)),
                    scaled_only=sum(s and not (c or u)
                                    for c, u, s in zip(ce, unit, scaled, strict=True)))
            out["questions"][reader] = answers
    return out


def report(inputs, pins):
    """Accept any fit order with corresponding pins. All pairings use actual outcomes."""
    need(len(inputs) == len(pins) == len(set(pins)) == len(FITS))
    need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    ref = dict(parameters=58851, seed=design.ROOT, updates=design.UPDATES,
               design=design.inventory(), secondary=binding.inventory())
    ordinary = [(n, i, design.quartet(False, i, n).digest())
                for n in design.LENGTHS for i in range(design.FAMILIES)]
    panels = [binding.panel(i) for i in range(binding.LAYOUTS)]
    questions = [(i, j, q.q.digest()) for i, panel in enumerate(panels) for j, q in enumerate(panel)]
    cells = {n: {} for n in (0, *design.LENGTHS)}
    train, hits, states = {}, {}, set()
    for path, pin in zip(inputs, pins, strict=True):
        fit, item = _normalize(pages.read(path, pin))
        need(fit not in train)
        if not train:
            need(type(item["torch"]) is str and item["torch"])
            ref.update(before=_sha(item["before"]), torch=item["torch"])
            states.add(ref["before"])
        train[fit] = _training(fit, item, pin, ref)
        need(item["after"] not in states)
        states.add(item["after"])
        for (n, mode), rows in _ordered(fit, item, ordinary, questions, hits).items():
            intact = mode == "intact"
            cells[n][fit, mode] = _ordinary(rows, intact) if n else _layouts(rows, panels, intact)
    need(train.keys() == set(FITS) and len({x["misses"] for x in train.values()}) == 1)
    change = {fit: {m: _pair(cells[1280][fit, m], cells[640][fit, m])
                    for m in modes(fit, False)} for fit in FITS}
    return dict(version=VERSION, registration=DESIGN, generated_only=True, device="cpu", **ref,
                training=train, four_record=_panel(cells[0], True), length_change=change,
                two_record={str(n): _panel(cells[n], False) for n in design.LENGTHS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--inputs", type=Path, nargs=12, required=True)
    parser.add_argument("--sha256", nargs=12, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.inputs, args.sha256), sort_keys=True, allow_nan=False, indent=2))
