"""Verify six generated fits and describe matched interventions without exporting cases."""
import argparse
from hashlib import sha256
import json
from operator import itemgetter
from pathlib import Path
from random import Random

from equality_probe import binding, design, statistics as stats
from equality_probe.summary import _controls, _finite, _mean, _sha, need

BASELINE = "2827792843bd9872afb74029e14b6ff00f64bc0f401a0195486b967bc580ee5c"
VERSION = "page-comparison-v1"
ARMS = ("P1", "P2")
OPS = ("sum", "squares", "product")
FITS = tuple(f"{a} {op}" for a in ARMS for op in OPS)
ORIGINAL = ("P1 original", "P2 original")
QUESTION_FITS = ("P2 sum", "P2 squares", "P2 product", "P1 product")
HEADER = ("before", "torch", "design", "secondary", "seed", "updates", "parameters",
          "generated_only", "device")
FIELDS = {"digest", "mode", "hits", "greedy", "nll", "margin"}
LAYOUT_METRICS = {"greedy": "perfect_layouts", "strict": "strict_layouts"}


def read(path, pin):
    def unique(items):
        obj = dict(items)
        need(len(obj) == len(items))
        return obj

    data = path.read_bytes()
    need(sha256(data).hexdigest() == _sha(pin))
    return json.loads(data, object_pairs_hook=unique, parse_constant=lambda _: need(False))


def modes(fit, four):
    arm = fit[:2]
    out = ("intact", "no_memory") if four else design.modes(arm)
    if fit not in ORIGINAL:
        out += ("residual_off",)
        if four and arm == "P2":
            out += ("no_feedback",)
    return out


def comparisons(four):
    """Named ordered pairs. Each ablation uses the same fit on both sides."""
    for arm in ARMS:
        for op, ref in (("product", "sum"), ("product", "squares"), ("squares", "sum")):
            yield (f"{arm} {op}", "intact"), (f"{arm} {ref}", "intact")
    for op in (*OPS, "original"):
        yield (f"P2 {op}", "intact"), (f"P1 {op}", "intact")
    for fit in (*FITS, *ORIGINAL):
        for mode in modes(fit, four)[1:]:
            yield (fit, "intact"), (fit, mode)
    if four:
        for fit in FITS:
            yield (fit, "intact"), (fit[:2] + " original", "intact")


def name(left, right):
    return left[0] + " - " + (right[0] if right[1] == "intact" else right[1])


def _training(raw, pin, ref):
    need(set(raw) == {"arm", "operation", "seed", "parameters", "torch", "generated",
                      "before", "after", "training", "max_error", "records", "binding", "extra"})
    need(type(raw["seed"]) is type(raw["parameters"]) is int
         and all(raw[k] == ref[k] for k in ("seed", "parameters", "torch", "before"))
         and raw["generated"] == ref["design"] and raw["binding"]["panel"] == ref["secondary"]
         and set(raw["binding"]) == {"panel", "max_error", "rows"})
    _controls(raw["max_error"], {"future", "permutation", "no_memory"})
    _controls(raw["binding"]["max_error"], {"future", "no_memory"})
    t = raw["training"]
    need(set(t) == {"norms", "losses", "misses"})
    for xs in (t["losses"], t["norms"]):
        need(type(xs) is list and len(xs) == design.UPDATES
             and all(_finite(x) and x >= 0 for x in xs))
    need(type(t["misses"]) is int and 0 <= t["misses"] <= 4 * design.UPDATES)
    return dict(sha256=_sha(pin), final_state=_sha(raw["after"]), misses=t["misses"],
                mean_nll_32=[_mean(t["losses"][i:i+32]) for i in range(0, design.UPDATES, 32)],
                clipped=sum(x > 1 for x in t["norms"]), max_error=raw["max_error"],
                binding_error=raw["binding"]["max_error"])


def _ordered(raw, ordinary, panels, hits):
    """The extra stream has no coordinates. Bind it to frozen position and input digest."""
    arm = raw["arm"]
    questions = [(i, j, q.q.digest()) for i, panel in enumerate(panels)
                 for j, q in enumerate(panel)]
    two, four = {}, {}

    def check(row, mode, digest, **coords):
        need(type(row) is dict and row.keys() == FIELDS | coords.keys()
             and row["mode"] == mode and row["digest"] == digest
             and all(type(row[k]) is type(v) and row[k] == v for k, v in coords.items()))
        values = stats._quartet(row)
        for g, m in zip(row["greedy"], row["margin"], strict=True):
            need(g < 96 and (g != 91 or m > 0) and (g != 90 or m <= 0))
        if mode in ("no_memory", "no_sparse"):
            need(not any(row["hits"]))
        else:
            # Lexical selection precedes the intervention. Keep any common misses.
            need(hits.setdefault(digest, row["hits"]) == row["hits"])
        return values

    records, rows, extra = raw["records"], raw["binding"]["rows"], raw["extra"]
    need(all(type(x) is list for x in (records, rows, extra)))
    expected = ((n, i, h, m) for n, i, h in ordinary for m in design.modes(arm))
    for r, (n, i, h, m) in zip(records, expected, strict=True):
        v = check(r, m, h, arm=arm, family=i, length=n)
        two.setdefault((n, m), []).append(v)
    expected = ((i, j, h, m) for i, j, h in questions for m in ("intact", "no_memory"))
    for r, (i, j, h, m) in zip(rows, expected, strict=True):
        check(r, m, h, layout=i, query=j)
        four.setdefault(m, []).append(r)

    # additional() logs "intact" with the residual disabled, then restores it
    # before the final P2 feedback intervention on the four-record panel only.
    cut, end = len(ordinary), len(ordinary) + len(questions)
    need(len(extra) == end + (len(questions) if arm == "P2" else 0))
    for r, (n, _, h) in zip(extra[:cut], ordinary, strict=True):
        two.setdefault((n, "residual_off"), []).append(check(r, "intact", h))
    for m, group in (("residual_off", extra[cut:end]), ("no_feedback", extra[end:])):
        if group:
            for r, (_, _, h) in zip(group, questions, strict=True):
                check(r, "intact" if m == "residual_off" else m, h)
            four[m] = group
    return two, four


def _compact(scores):
    out = dict(scores)
    minima = out.pop("minimum_signed_margin")
    need(len(minima) == binding.LAYOUTS and all(_finite(x) for x in minima))
    out["layout_minimum"] = dict(low=min(minima), mean=_mean(minima), high=max(minima))
    return out


def _layouts(rows, panels, intact):
    """Reindex query-specific rows by archive before checking all four queries."""
    fixed_q = fixed_a = correct = 0
    perfect, minima = [], []
    for i, panel in enumerate(panels):
        archives, signed = [], []
        for q, row in zip(panel, rows[4*i:4*i+4], strict=True):
            answers = [x == y for x, y in zip(row["greedy"], design.LABELS, strict=True)]
            signed.extend(m if y == 91 else -m
                          for m, y in zip(row["margin"], design.LABELS, strict=True))
            correct += sum(answers)
            fixed_q += all(answers)
            archives.append([answers[k] for k in q.row_index])
        complete = [all(a) for a in zip(*archives, strict=True)]
        fixed_a += sum(complete)
        perfect.append(all(complete))
        minima.append(min(signed))
    flags = dict(greedy=perfect, strict=[x > 0 for x in minima])
    scores = dict(correct=correct, fixed_queries=fixed_q, fixed_archives=fixed_a,
                  nll=_mean([x for r in rows for x in r["nll"]]),
                  hits=sum(sum(r["hits"]) for r in rows) if intact else None,
                  perfect_layouts=sum(perfect), strict_layouts=sum(flags["strict"]),
                  minimum_signed_margin=minima)
    return _compact(scores), flags


def _paired(a, b):
    both = sum(x and y for x, y in zip(a, b, strict=True))
    return dict(both=both, left_only=sum(a) - both, right_only=sum(b) - both,
                neither=len(a) - sum(a) - sum(b) + both)


def _four(new, ref):
    scores = {fit: {} for fit in (*FITS, *ORIGINAL)}
    flags = {}
    for (fit, m), (score, outcomes) in new.items():
        scores[fit][m], flags[fit, m] = score, outcomes
    for fit in ORIGINAL:
        for m in modes(fit, True):
            score = _compact(ref["binding"][fit[:2]][m])
            scores[fit][m] = score
            # All baseline cells had zero successful layouts. No unknown
            # pairing can be recovered from a nonzero partial total.
            need(all(score[k] == 0 for k in LAYOUT_METRICS.values()))
            flags[fit, m] = {k: [False] * binding.LAYOUTS for k in LAYOUT_METRICS}
    contrasts = {}
    for left, right in comparisons(True):
        a, b = (scores[fit][m] for fit, m in (left, right))
        contrasts[name(left, right)] = dict(
            delta={k: a[k] - b[k] for k in ("correct", "fixed_queries", "fixed_archives", "nll")},
            **{k: _paired(flags[left][k], flags[right][k]) for k in LAYOUT_METRICS})
    questions = {}
    for k in LAYOUT_METRICS:
        sums, squares, product, one = (flags[f, "intact"][k] for f in QUESTION_FITS)
        questions[k] = dict(
            more_than_both=sum(product) > max(sum(sums), sum(squares)),
            more_than_one_step=sum(product) > sum(one),
            product_only=sum(p and not (s or q)
                             for s, q, p in zip(sums, squares, product, strict=True)))
    return dict(scores=scores, contrasts=contrasts, questions=questions)


def _two(columns, ref, draws):
    scores = {fit: {m: stats._describe(columns[fit, m], m == "intact")
                    for m in modes(fit, False)} for fit in FITS}
    scores.update({fit: ref["arms"][fit[:2]] for fit in ORIGINAL})
    contrasts = {}
    for left, right in comparisons(False):
        if left[0] in ORIGINAL:
            key = "P2-P1" if right[1] == "intact" else f"{left[0][:2]}-{right[1]}"
            effect = ref["contrasts"][key]
        else:
            effect = {k: stats._effect(columns[left][j], columns[right][j], draws)
                      for j, k in enumerate(stats.METRICS)}
        contrasts[name(left, right)] = effect
    # Historical per-family observations are unavailable for these differences.
    delta = {fit: {k: scores[fit]["intact"][k] - scores[fit[:2] + " original"]["intact"][k]
                   for k in stats.METRICS} for fit in FITS}
    return dict(scores=scores, contrasts=contrasts, delta_original=delta)


def report(inputs, pins, baseline):
    """Read paths with corresponding SHA256 pins in arbitrary fit order."""
    ref = read(baseline, BASELINE)
    need(ref["version"] == "tiny-equality-v1" and ref["generated_only"] is True
         and ref["device"] == "cpu" and ref["seed"] == design.ROOT
         and ref["updates"] == design.UPDATES and ref["parameters"] == 58851
         and ref["design"] == design.inventory() and ref["secondary"] == binding.inventory())
    need(len(inputs) == len(pins) == len(FITS) and len(set(pins)) == len(FITS))
    ordinary = [(n, i, design.quartet(False, i, n).digest())
                for n in design.LENGTHS for i in range(design.FAMILIES)]
    panels = [binding.panel(i) for i in range(binding.LAYOUTS)]
    training = {fit: ref["training"][fit[:2]] for fit in ORIGINAL}
    states = {ref["before"], *(t["final_state"] for t in training.values())}
    columns = {n: {} for n in design.LENGTHS}
    layouts, hits = {}, {}
    for path, pin in zip(inputs, pins, strict=True):
        raw = read(path, pin)
        need(type(raw) is dict and raw.get("arm") in ARMS and raw.get("operation") in OPS)
        fit = f'{raw["arm"]} {raw["operation"]}'
        training_row = _training(raw, pin, ref)
        need(fit not in training and raw["after"] not in states)
        training[fit] = training_row
        states.add(raw["after"])
        two, four = _ordered(raw, ordinary, panels, hits)
        for (n, m), rows in two.items():
            columns[n][fit, m] = tuple(zip(*rows, strict=True))
        for m, rows in four.items():
            layouts[fit, m] = _layouts(rows, panels, m == "intact")
    need(len({training[f]["misses"] for f in FITS}) == 1)
    bootstrap = ref["primary"]["bootstrap"]
    need(bootstrap["families"] == design.FAMILIES and bootstrap["draws"] == 10000
         and bootstrap["seed"] == design.ROOT)
    rng = Random(design.ROOT)
    draws = [itemgetter(*(rng.randrange(design.FAMILIES) for _ in range(design.FAMILIES)))
             for _ in range(bootstrap["draws"])]
    return dict(version=VERSION, baseline=BASELINE, **{k: ref[k] for k in HEADER},
                training=training, bootstrap=bootstrap, four_record=_four(layouts, ref),
                two_record={str(n): _two(c, ref["primary"]["lengths"][str(n)], draws)
                            for n, c in columns.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--inputs", type=Path, nargs=6, required=True)
    parser.add_argument("--sha256", nargs=6, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.inputs, args.sha256, args.baseline), sort_keys=True,
                     allow_nan=False, indent=2))
