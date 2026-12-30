"""Direct one-bank replay of the registered generation units. Aggregate outputs only."""

import math

import torch
from torch.nn import functional as F

from chain_dev import generate
from content_reader import panel
from data import check
from evaluation import development as dev, linked as linked_dev

from . import generation, runtime


TOLERANCE = 1e-5
QUERIES = {"linked": 16, "single": 6}
BANK = dict(bank_preparations=1, prepared_blocks=1, key_pages=3, value_pages=3)
WORK = dict(
    index_queries=1,
    gate_decisions=1,
    pointer_extra_lookups=1,
    gate_id_pages=2,
    gate_visible_pages=1,
    copy_id_pages=2,
    reveal_rounds=4,
    generated_slots=32,
)
LOSSES = ("first_nll", "causal_nll")
MISMATCHES = tuple(
    f"{k}_mismatches"
    for k in (
        "lexical_pair",
        "protected_pair",
        "decision",
        "chosen_pair",
        "first",
        "exact",
        "bank",
        "work",
        *LOSSES,
    )
)
MAXIMA = tuple(f"max_{k}_error" for k in LOSSES)
COUNTS = (
    "queries",
    "accepted",
    "rejected",
    "first",
    "exact",
    "mismatched_queries",
    *MISMATCHES,
    *BANK,
    *WORK,
)


def _blank():
    return {**dict.fromkeys(COUNTS, 0), **dict.fromkeys(MAXIMA, 0.0)}


def _scores(ready, prediction, y):
    """Use the shared answer scorer's shifted logits, with just the selected trajectory."""
    n = len(y)
    check(
        y.shape == (n,)
        and n in (3, 4)
        and bool(((y >= 0) & (y < ready.model.cfg.text_vocab)).all()),
        "wrong answer IDs",
    )
    logits = [prediction.first]
    masked = y.new_full((1, 1, 32), ready.model.cfg.mask_id)
    for k in range(1, n):
        masked[0, 0, k - 1] = y[k - 1]
        h, _, _ = ready.model.denoise(masked, y.new_full((1, 1), 4), *ready.prepared)
        base = dev.slot_logits(ready.model, h, ready.prepared[2], (slice(None), 0, k))
        if ready.address is not None:
            base = generate.augmented(base, ready.address, y.new_tensor([k]))
        logits.append(base)
    loss = F.cross_entropy(torch.cat(logits), y, reduction="none")
    check(bool(torch.isfinite(loss).all()), "nonfinite selected answer loss")
    return dict(
        first=int(prediction.first.argmax(-1) == y[0]),
        exact=int((prediction.tokens[:n] == y).all()),
        first_nll=float(loss[0]),
        causal_nll=float(loss.mean()),
    )


def _observe(row, ready, prediction, target, native, protected, flag):
    # The worker joins the validated raw pair to each audited parent answer.
    for parent in (native, protected):
        pair = parent["pair"]
        check(
            type(pair) is list
            and len(pair) == 2
            and pair[0] != pair[1]
            and all(type(i) is int and 0 <= i < ready.offset // 16 - 1 for i in pair),
            "invalid parent pair",
        )
    expected = generation._pair(native, protected, flag)[1]["mixed"]
    check(
        len(target) == native["tokens"]
        and all(
            type(expected[k]) is float and math.isfinite(expected[k]) and expected[k] >= 0
            for k in LOSSES
        ),
        "invalid parent scores",
    )
    actual = _scores(ready, prediction, dev._tensor(ready.model, target))
    (decision,) = ready.decisions
    accepted = decision.lookup
    expected_pair = (protected if flag.lookup else native)["pair"]
    work = ready.work
    check(all(type(work[k]) is int and work[k] >= 0 for k in (*BANK, *WORK)), "invalid work")
    bad = dict(
        lexical_pair=ready.lexical[0, 0].tolist() != native["pair"],
        protected_pair=ready.protected[0, 0].tolist() != protected["pair"],
        decision=decision != flag
        or not (
            accepted
            == ready.accepted.item()
            == (ready.address is not None)
            == bool(work["accepted"])
        ),
        chosen_pair=ready.pair[0, 0].tolist() != expected_pair,
        bank=any(work[k] != v for k, v in BANK.items()),
        work=any(work[k] != v for k, v in WORK.items()),
    )
    row["queries"] += 1
    row["accepted" if accepted else "rejected"] += 1
    for k in (*BANK, *WORK):
        row[k] += work[k]
    for k in ("first", "exact"):
        row[k] += actual[k]
        bad[k] = actual[k] != expected[k]
    for k in LOSSES:
        error = abs(actual[k] - expected[k])
        row[f"max_{k}_error"] = max(error, row[f"max_{k}_error"])
        bad[k] = error > TOLERANCE
    row["mismatched_queries"] += int(any(bad.values()))
    for k, value in bad.items():
        row[f"{k}_mismatches"] += int(value)


def run_unit(model, reader, signature, gate, label, args, native, protected, flags):
    """Replay one linked document or six-view single trial. Use the worker's CPU context."""
    check(label in QUERIES and len(flags) == QUERIES[label], "wrong unit or decision count")
    check(
        torch.is_inference_mode_enabled()
        and torch.is_autocast_enabled("cpu")
        and torch.get_autocast_dtype("cpu") == torch.bfloat16
        and model.bos.device.type == "cpu"
        and not model.training,
        "expected CPU BF16 inference",
    )
    row = _blank()
    engines = (model, reader, signature, gate)
    if label == "linked":
        info, tokens, annotations = args
        check(
            len(annotations) == 16
            and all(
                {k: v for k, v in parent.items() if k != "answers"} == info
                and len(parent["answers"]) == 16
                for parent in (native, protected)
            ),
            "unpaired linked document",
        )
        seed = 210000 + linked_dev.LANGUAGES.index(info["domain"]) * 10000 + info["id"] * 100
        stream = runtime.Stream(*engines)
        cursor = 0
        for j, ann in enumerate(annotations):
            cut, end = ann["answer"]
            check(
                cursor < cut < end <= len(tokens) and cut % 32 == 0 and end - cut in (3, 4),
                "invalid linked prefix",
            )
            stream.commit(dev._tensor(model, tokens[None, cursor:cut]))
            ready = stream.prepare(seed + j)
            prediction = ready.generate()
            _observe(
                row,
                ready,
                prediction,
                tokens[cut:end],
                native["answers"][j],
                protected["answers"][j],
                flags[j],
            )
            cursor = cut
            del ready, prediction
    else:
        doc, d, j = args
        identity, prefixes, labels = panel.inputs(doc, d, j)
        check(
            all(
                parent["identity"] == identity and set(parent["scores"]) == set(panel.CONDITIONS)
                for parent in (native, protected)
            ),
            "unpaired single-key trial",
        )
        for name, prefix, target, flag in zip(
            panel.CONDITIONS, prefixes, labels, flags, strict=True
        ):
            stream = runtime.Stream(*engines).commit(dev._tensor(model, prefix[None]))
            ready = stream.prepare(9000 + d * 20 + j)
            prediction = ready.generate()
            check(len(target) == 4, "wrong single-key answer width")
            _observe(
                row,
                ready,
                prediction,
                target,
                native["scores"][name],
                protected["scores"][name],
                flag,
            )
            del stream, ready, prediction
    return check_unit(label, row)


def check_unit(label, row):
    """Check a resumable aggregate. Retain negative results for the final verdict."""
    check(
        label in QUERIES and type(row) is dict and row.keys() == set((*COUNTS, *MAXIMA)),
        "wrong verification record",
    )
    n = QUERIES[label]
    check(
        all(type(row[k]) is int and 0 <= row[k] < 1 << 63 for k in COUNTS)
        and all(type(row[k]) is float and math.isfinite(row[k]) and row[k] >= 0 for k in MAXIMA)
        and row["queries"] == n == row["accepted"] + row["rejected"]
        and max(row["first"], row["exact"]) <= n
        and max(row[k] for k in MISMATCHES)
        <= row["mismatched_queries"]
        <= min(n, sum(row[k] for k in MISMATCHES)),
        "invalid verification counts",
    )
    for k in LOSSES:
        check(
            (row[f"max_{k}_error"] > TOLERANCE) == bool(row[f"{k}_mismatches"]),
            "unreported loss discrepancy",
        )
    for group, expected in (("bank", BANK), ("work", WORK)):
        check(
            row[f"{group}_mismatches"] or all(row[k] == n * v for k, v in expected.items()),
            "unreported work discrepancy",
        )
    return row


def _aggregate(rows):
    total = {k: sum(x[k] for x in rows) for k in COUNTS}
    total.update({k: max(x[k] for x in rows) for k in MAXIMA})
    return dict(units=len(rows), **total, passed=total["mismatched_queries"] == 0)


def summarize(linked, single):
    """Aggregate all 752 queries without retaining answers, IDs or per-case results."""
    for label, rows, n in (("linked", linked, 32), ("single", single, 40)):
        check(type(rows) is list and len(rows) == n, "missing generation units")
        for row in rows:
            check_unit(label, row)
    overall = _aggregate(linked + single)
    return dict(
        linked=_aggregate(linked),
        single=_aggregate(single),
        overall=overall,
        tolerance_nats=TOLERANCE,
        passed=overall["passed"],
    )
