"""Identify the importance of address order on the same two retrieved records."""

import numpy as np
import torch

from data import check
from evaluation import linked
from revision_order import candidates
from revision_transfer import LANGUAGES, paired, describe

MODES = ("native", "later", "earlier")


def verify_bank(base, altered):
    # The first 16 tokens in the sparse bank are the compulsory recent page.
    # The state subtraction and reader are recomputed in the alternate order.
    for a, b in zip(base[1:3], altered[1:3], strict=True):
        check(
            a.shape == b.shape
            and a.size(-2) == 48
            and torch.equal(a[..., :16, :], b[..., :16, :])
            and torch.equal(a[..., 16:, :].roll(16, -2), b[..., 16:, :]),
            "changed K/V",
        )
    check(
        torch.equal(base[3], altered[3])
        and torch.equal(base[4], altered[4])
        and torch.equal(base[5].ids.roll(16, -1), altered[5].ids)
        and torch.equal(base[5].recent, altered[5].recent),
        "different bank support",
    )


@torch.inference_mode()
def generate(m, past, seed):
    live, path = linked._read(m, past, seed, "learned")
    bank = live[2]
    ids = bank[5].ids.view(1, 1, 2, 16)
    pair = ids.new_tensor(path["pages"]).view(1, 1, 2)
    use, later, earlier = candidates(bank[5].recent, pair, ids)
    slots = {tuple(path["pages"]): linked._predict(m, live, seed)[:2]}
    result = {"native": slots[tuple(path["pages"])]}
    for mode, ordered in zip(MODES[1:], (later, earlier), strict=True):
        selected = tuple(ordered[0, 0].tolist())
        if selected not in slots:
            check(
                use.item() and list(selected) == path["pages"][::-1],
                "unsupported switch",
            )
            alternate, _ = linked._read(m, past, seed, "forced", list(selected))
            verify_bank(bank, alternate[2])
            slots[selected] = linked._predict(m, alternate, seed)[:2]
        result[mode] = slots[selected]
    check(len(slots) == 1 + int(use), "wrong intervention count")
    return path["pages"], bool(use), result


def grade(pred, latest, old):
    values, logits = pred
    check(
        len(latest) == len(old) == len(values) == 4 and not torch.equal(latest, old),
        "wrong targets",
    )
    comparable = bool(latest[0] != old[0])
    gap = (logits[0, latest[0]] - logits[0, old[0]]).float().item()
    return dict(
        latest=int(torch.equal(values, latest)),
        stale=int(torch.equal(values, old)),
        latest_first=int(values[0] == latest[0]),
        stale_first=int(values[0] == old[0]),
        contrast=gap if comparable else None,
    )


@torch.inference_mode()
def score_doc(m, meta, tokens, annotations):
    check(meta["task"] == "update" and len(annotations) == 16, "wrong document")
    seed = 210000 + LANGUAGES.index(meta["domain"]) * 10000 + meta["id"] * 100
    past = None
    cursor = 0
    rows = []
    for i, ann in enumerate(annotations):
        start, end = ann["answer"]
        past = m.commit(linked._tensor(m, tokens[None, cursor:start]), past)
        cursor = start
        pages, eligible, outputs = generate(m, past, seed + i)
        stale, new = ann["evidence"]
        latest = linked._tensor(m, tokens[start:end])
        old = linked._tensor(m, tokens[stale + 8 : stale + 12])
        check(
            stale < new < start
            and (tokens[new + 8 : new + 12] == tokens[start:end]).all(),
            "reversed update",
        )
        rows.append(
            dict(
                eligible=eligible,
                later_first=pages[0] > pages[1],
                new=int(new // 16 in pages),
                old=int(stale // 16 in pages),
                same_first=bool(latest[0] == old[0]),
                predictions={k: grade(outputs[k], latest, old) for k in MODES},
            )
        )
    return dict(meta=meta, rows=rows)


def validate(record, meta, reference):
    check(
        record["meta"] == meta
        and all(reference[k] == v for k, v in meta.items())
        and len(record["rows"]) == len(reference["answers"]) == 16,
        "wrong revision",
    )
    for row, actual in zip(record["rows"], reference["answers"], strict=True):
        pred = row["predictions"]
        check(
            type(row["eligible"]) is bool
            and type(row["later_first"]) is bool
            and type(row["same_first"]) is bool
            and row["new"] == actual["selected"]
            and row["old"] == actual["stale_page"]
            and set(pred) == set(MODES),
            "coverage or identity changed",
        )
        for name, entry in pred.items():
            check(
                all(
                    type(entry[k]) is int and entry[k] in (0, 1)
                    for k in ("latest", "stale", "latest_first", "stale_first")
                )
                and entry["latest"] <= entry["latest_first"]
                and entry["stale"] <= entry["stale_first"]
                and entry["latest"] + entry["stale"] <= 1,
                "bad responses",
            )
            if row["same_first"]:
                check(
                    entry["contrast"] is None
                    and entry["latest_first"] == entry["stale_first"],
                    "noncomparable pair",
                )
            else:
                check(
                    type(entry["contrast"]) is float
                    and np.isfinite(entry["contrast"])
                    and entry["latest_first"] + entry["stale_first"] <= 1,
                    "bad prefix score",
                )
            if not row["eligible"] or name == (
                "later" if row["later_first"] else "earlier"
            ):
                check(entry == pred["native"], "changed score for same order")


def summary(rows, reference):
    check(len(rows) == len(reference) == 8, "8 source documents required")
    for r, doc in zip(rows, reference, strict=True):
        validate(r, r["meta"], doc)
    flat = [p for row in rows for p in row["rows"]]
    both = np.array([bool(p["new"] and p["old"]) for p in flat])
    check(int(both.sum()) == 111, "changed dual support")
    live = {
        k: np.asarray(
            [
                [x["predictions"][k]["latest"], x["predictions"][k]["stale"]]
                for x in flat
            ]
        ).reshape(2, 4, 16, 2)
        for k in MODES
    }
    gpu = np.asarray(
        [
            [q["learned"]["exact"], q["learned"]["stale"]]
            for doc in reference
            for q in doc["answers"]
        ]
    ).reshape(2, 4, 16, 2)
    control = {}
    for k in MODES:
        stats = [r["predictions"][k] for r in flat]
        subset = [z for z in stats if z["contrast"] is not None]
        sel = live[k].reshape(128, 2)[both]
        control[k] = dict(
            **describe(live[k]),
            dual_latest=int(sel[:, 0].sum()),
            dual_stale=int(sel[:, 1].sum()),
            distinct_first=len(subset),
            first_latest=sum(z["latest_first"] for z in subset),
            first_stale=sum(z["stale_first"] for z in subset),
            mean_first_log_odds=(
                float(np.mean([z["contrast"] for z in subset])) if subset else None
            ),
        )
    return dict(
        observed=control,
        gpu=describe(gpu),
        gpu_disagreements=int((live["native"] != gpu).any(-1).sum()),
        eligible=sum(z["eligible"] for z in flat),
        dual_eligible=sum(
            int(f and z["eligible"]) for f, z in zip(both, flat, strict=True)
        ),
        later_changes=sum(z["eligible"] and not z["later_first"] for z in flat),
        earlier_changes=sum(z["eligible"] and z["later_first"] for z in flat),
        earlier_minus_later=paired(live["earlier"], live["later"]),
        later_minus_native=paired(live["later"], live["native"]),
        earlier_minus_native=paired(live["earlier"], live["native"]),
    )
