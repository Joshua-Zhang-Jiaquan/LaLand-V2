"""Reconstruct each support from the prefix and verify private packet structure."""

import math
from collections import Counter

import numpy as np
import torch

from chain_dev import language, mix
from chain_transfer import training
from content_reader import panel
from data import check
from evaluation import development as dev
import shared_reader

from . import protocol as p

BYTES = {"index_bytes", "raw_reserved_bytes", "raw_used_bytes"}
TEXT_FLAGS = {
    "address_supported",
    "correct_top",
    "wrong_top",
    "touched",
    "use_both",
    "changed_companion",
}
TEXT_FLOATS = {
    "delta",
    "miss_penalty",
    "supported_delta",
    "mass",
    "gold_mass",
    "native_active",
    "native_nll",
    "mixed_nll",
    "inactive_nll",
}


def collect_work(total, work):
    for key, count in work.items():
        if key in BYTES:
            label = "peak_per_row_" + key
            total[label] = max(total[label], count)
        else:
            total[key] += count


def close(a, b, tolerance=1e-7):
    check(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tolerance, "score mismatch")


def choice(index, tokens, route, start, stop):
    """Offline check. Neither branch uses any tokens at or after stop."""
    check(
        type(start) is int
        and type(stop) is int
        and start == 16 * index.size
        and start < stop <= len(tokens)
        and start % 32 == stop % 32 == 0,
        "invalid address cursor",
    )
    trace = index.extend(tokens[start:stop]).compare_routes()
    pairs = trace.protected if route == "protected" else trace.lexical
    check(
        route in p.ROUTES
        and pairs[0] == trace.lexical[0]
        and 0 <= min(pairs) <= max(pairs) < stop // 16 - 1
        and pairs[0] != pairs[1],
        "noncausal pair",
    )
    item = training.take(tokens[:stop], pairs)
    count = dict(
        duplicate_ids=32 - len(np.unique(item[1])),
        candidate_pages=trace.staged_pages if route == "protected" else 62,
        frequency_reads=trace.count_reads if route == "protected" else 0,
        bridge_postings=trace.posting_slots - 62 if route == "protected" else 0,
    )
    return item, [int(x) for x in pairs], int(pairs != trace.lexical), count


def check_pair(pair, expected):
    check(
        type(pair) is list
        and len(pair) == 2
        and all(type(i) is int for i in pair)
        and pair == expected,
        "wrong selected pages",
    )


def verify_counts(work, route, start, stop, queries, counters):
    shared_reader.validate_work(work, route, start=start, stop=stop, queries=queries)
    check(all(work[k] == v for k, v in counters.items()), "posting, candidate or duplicate count")


def validate(entry, width, stale):
    flags = {"addressed", "changed_companion", "use_both"}
    check(
        set(entry) == flags | {"tokens", "native", "mixed"}
        and type(entry["tokens"]) is int
        and entry["tokens"] == width
        and width in (3, 4)
        and all(type(entry[k]) is int and entry[k] in (0, 1) for k in flags),
        "unregistered query record",
    )
    fields = {"first_nll", "causal_nll", "masked_nll"}
    bits = {"first", "exact"} | ({"stale"} if stale else set())
    for scorer in ("native", "mixed"):
        r = entry[scorer]
        check(
            set(r) == fields | bits
            and all(type(r[k]) is float and math.isfinite(r[k]) and r[k] >= 0 for k in fields)
            and all(type(r[k]) is int and r[k] in (0, 1) for k in bits)
            and r["exact"] + r.get("stale", 0) <= 1
            and r["causal_nll"] * width + 1e-5 >= r["first_nll"],
            "inconsistent answer scores",
        )


def group_error(total, matched, budget, change):
    """Excess beyond the feasible interval when only the total neural NLL is known.

    For each slot, its NLL increment at neural loss x is concave and
    nonincreasing. The minimum sum on a fixed nonnegative simplex occurs
    at some vertex. The sum at all zeros is a valid upper bound.
    """
    check(
        budget >= -1e-5
        and math.isfinite(budget)
        and math.isfinite(change)
        and total.ndim == matched.ndim == 1
        and total.shape == matched.shape
        and len(total) > 0,
        "invalid grouped losses",
    )

    def at(x):
        return -torch.logaddexp(torch.log1p(-mix.BETA * total), (mix.BETA * matched).log() + x)

    zero = at(0.0)
    hi = float(zero.sum())
    lo = hi + float((at(max(budget, 0.0)) - zero).min())
    return max(0.0, change - hi, lo - change)


def numerical(entry, mass, y):
    """Retain and disclose deviations. FP32 error budget is from the earlier selector audit."""
    from selector_stability.answers import SANITY

    check(SANITY == 0.001 and mix.BETA == 0.5, "changed numerical policy")
    left, right = entry["native"], entry["mixed"]
    n = len(y)
    ids = torch.as_tensor(np.asarray(y).copy(), dtype=torch.long)
    matched = (mass.value[0, :n] * (ids[:, None] == mass.ids[0])).sum(-1)
    total = mass.total()[0, :n]
    check(
        bool(((0 <= matched) & (matched <= total + 1e-12) & (total <= 1 + 1e-12)).all()),
        "invalid matched mass",
    )
    log_kept = torch.log1p(-mix.BETA * total)
    predicted = -torch.logaddexp(log_kept[0] - left["first_nll"], (mix.BETA * matched[0]).log())
    gap = abs(float(predicted) - right["first_nll"])
    masked = group_error(
        total, matched, n * left["masked_nll"], n * (right["masked_nll"] - left["masked_nll"])
    )
    rest = group_error(
        total[1:],
        matched[1:],
        n * left["causal_nll"] - left["first_nll"],
        n * (right["causal_nll"] - left["causal_nll"]) - (float(predicted) - left["first_nll"]),
    )
    error = max(masked, rest) / n
    slack = max(
        right[name] - left[name] for name in ("causal_nll", "masked_nll", "first_nll")
    ) - math.log(2)
    check(gap < SANITY and error < SANITY and slack < SANITY, "unexplained mixture residual")
    return dict(
        first_reconstruction_error=gap,
        answer_mean_bound_residual=max(error, 0.0),
        global_excess=max(slack, 0.0),
        exceeds_initial_guard=int(slack > 1e-5),
    )


def check_query(entry, reader, route, index, tokens, start, stop, y, stale):
    work = entry["work"]
    result = {k: v for k, v in entry.items() if k not in ("work", "pair")}
    validate(result, len(y), stale)
    item, pair, changed, cost = choice(index, tokens, route, start, stop)
    check_pair(entry["pair"], pair)
    verify_counts(work, route, start, stop, 1, cost)
    mass, top, use = reader.address([item])
    expected = int(np.array_equal(top[0, : len(y)].numpy(), y))
    check(
        (result["addressed"], result["use_both"], result["changed_companion"])
        == (expected, int(use.item()), changed),
        "wrong support or switch",
    )
    result["precision"] = numerical(result, mass, y)
    return result


def query_packet(rows, root, reader, route):
    linked = []
    single = []
    counts = {"linked": Counter(), "single": Counter()}
    for row, (label, args) in zip(rows, p.inputs(root, "generation"), strict=True):
        bind(row, label, args)
        z = row["result"]
        if label == "linked":
            info, tokens, annotations = args
            check(type(z) is list and len(z) == len(annotations) == 16, "linked inventory")
            index = mix.ConditionalIndex()
            cursor = 0
            answers = []
            for entry, annotation in zip(z, annotations, strict=True):
                cut, end = annotation["answer"]
                answers.append(
                    check_query(
                        entry,
                        reader,
                        route,
                        index,
                        tokens,
                        cursor,
                        cut,
                        tokens[cut:end],
                        info["task"] == "update",
                    )
                )
                collect_work(counts["linked"], entry["work"])
                cursor = cut
            linked.append(dict(info, answers=answers))
        else:
            identity, prefixes, ys = panel.inputs(*args)
            check(
                set(z) == {"identity", "scores"}
                and z["identity"] == identity
                and set(z["scores"]) == set(panel.CONDITIONS),
                "wrong layout inventory",
            )
            scores = {}
            for name, prefix, y in zip(panel.CONDITIONS, prefixes, ys, strict=True):
                entry = z["scores"][name]
                scores[name] = check_query(
                    entry,
                    reader,
                    route,
                    mix.ConditionalIndex(),
                    prefix,
                    0,
                    len(prefix),
                    y,
                    name == "latest",
                )
                collect_work(counts["single"], entry["work"])
            single.append(dict(identity=identity, scores=scores))
    check(len(linked) == 32 and len(single) == 40, "incomplete answer inventory")
    return dict(linked=linked, single=single), counts


def bind(row, label, args):
    check(
        set(row) == {"key", "label", "result"}
        and row["label"] == label
        and p.canonical(row["key"]) == p.canonical(p.key(label, args)),
        "panel or item order changed",
    )


def text_fields(row):
    check(
        set(row) == TEXT_FLAGS | TEXT_FLOATS | {"fingerprint", "suffix", "work", "pairs"}
        and all(type(row[k]) is float and math.isfinite(row[k]) for k in TEXT_FLOATS)
        and all(type(row[k]) is int and 0 <= row[k] <= 32 for k in TEXT_FLAGS),
        "invalid text entry",
    )
    check(
        0 <= row["gold_mass"] <= row["mass"] + 1e-9
        and row["mass"] <= 32 + 1e-9
        and row["miss_penalty"] >= 0
        and row["native_active"] >= 0
        and row["inactive_nll"] >= 0
        and row["mixed_nll"] >= row["inactive_nll"]
        and row["delta"] <= 32 * math.log(2) + 1e-8,
        "invalid sums",
    )
    close(row["inactive_nll"] + row["native_active"], row["native_nll"])
    close(row["mixed_nll"] - row["native_nll"], row["delta"])
    close(row["miss_penalty"] + row["supported_delta"], row["delta"])


def text_batch(rows, docs, size, route, reader):
    items = []
    check(len(rows) == len(docs) == 2 and size in p.SIZES, "wrong text batch")
    for record, doc in zip(rows, docs, strict=True):
        x = doc[-size:]
        text_fields(record)
        check(
            record["fingerprint"] == dev._digest(x) and record["suffix"] == dev._digest(x[-256:]),
            "text changed",
        )
        index = mix.ConditionalIndex()
        previous = changed = 0
        counters = Counter()
        for observed, cut in zip(record["pairs"], range(size - 256, size, 32), strict=True):
            item, pair, replaced, work = choice(index, x, route, previous, cut)
            check_pair(observed, pair)
            changed += replaced
            counters.update(work)
            items.append(item)
            previous = cut
        check(changed == record["changed_companion"], "wrong route comparison")
        verify_counts(record["work"], route, 0, size, 8, counters)
    mass, top, use = reader.address(items)
    gold = torch.tensor(docs[:, -256:].astype(np.int64)).reshape(-1, 32)[:, :4]
    # A zero neural loss is enough to reconstruct every support-only summand.
    derived = language.contributions(mass, gold, torch.zeros(gold.shape, dtype=torch.double), top)
    for j, record in enumerate(rows):
        check(int(use.reshape(2, 8)[j].sum()) == record["use_both"], "wrong selector decision")
        for key in (
            "miss_penalty",
            "mass",
            "gold_mass",
            "touched",
            "address_supported",
            "wrong_top",
            "correct_top",
        ):
            expected = derived[key].reshape(2, -1)[j].sum().item()
            close(record[key], expected)
        from selector_stability.bounds import bound

        block = slice(8 * j, 8 * (j + 1))
        bound(
            mass.total()[block].numpy().reshape(-1),
            mass.matched(gold)[block].numpy().reshape(-1),
            np.ones(32, dtype=bool),
            record["delta"],
            record["native_active"],
        )
        if record["address_supported"] == 0:
            close(record["supported_delta"], 0.0)


def independent(item, rows, stats):
    """Audit a native suffix replay with no reuse of the reader's logits."""
    check(
        isinstance(item, dict)
        and set(item) == {"native_inactive", "mass"}
        and type(item["native_inactive"]) is list
        and len(rows) == len(item["native_inactive"]) == 2,
        "invalid independent scores",
    )
    for total, row in zip(item["native_inactive"], rows, strict=True):
        check(type(total) is float and total >= 0, "invalid independent loss")
        close(total, row["inactive_nll"])
        stats["independent_inactive_documents"] += 1
        stats["independent_inactive_tokens"] += 224
        stats["max_independent_sum_difference"] = max(
            stats["max_independent_sum_difference"], abs(total - row["inactive_nll"])
        )
    mass = item["mass"]
    check(
        type(mass) is dict
        and set(mass)
        == {"eps_multiple", "coordinates", "flagged", "nonfinite", "nonpositive", "batches"}
        and all(type(x) is int for x in mass.values())
        and mass["batches"] == 1
        and mass["coordinates"] == 4096
        and mass["eps_multiple"] == 16
        and mass["nonfinite"] == 0
        and 0 <= mass["nonpositive"] <= mass["flagged"] <= mass["coordinates"],
        "invalid background mass inspection",
    )
    for k in ("coordinates", "flagged", "nonfinite", "nonpositive", "batches"):
        stats["independent_mass_" + k] += mass[k]
    stats["independent_mass_eps_multiple"] = mass["eps_multiple"]


def panel_fields(result, sample):
    check(
        set(result) == (set(map(str, p.SIZES)) | ({"independent"} if sample else set())),
        "wrong length inventory",
    )
    if sample:
        check(
            type(result["independent"]) is dict
            and set(result["independent"]) == set(map(str, p.SIZES)),
            "independent panel lengths",
        )


def text_packet(rows, root, reader, route):
    counts = {str(n): Counter() for n in p.SIZES}
    text = {str(n): [] for n in p.SIZES}
    for row, (label, args) in zip(rows, p.inputs(root, "text"), strict=True):
        bind(row, label, args)
        sample = route == "native" and args[2] == 0
        panel_fields(row["result"], sample)
        for n in p.SIZES:
            data = row["result"][str(n)]
            text_batch(data, args[0], n, route, reader)
            if sample:
                independent(row["result"]["independent"][str(n)], data, counts[str(n)])
            for item in data:
                collect_work(counts[str(n)], item["work"])
                text[str(n)].append({k: v for k, v in item.items() if k not in ("work", "pairs")})
    check(all(len(records) == 256 for records in text.values()), "incomplete text inventory")
    if route == "native":
        check(
            all(
                row["independent_inactive_documents"] == 8
                and row["independent_inactive_tokens"] == 1792
                and row["independent_mass_batches"] == 4
                for row in counts.values()
            ),
            "independent sample not complete",
        )
    return text, counts
