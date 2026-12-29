"""Fresh linked development answers, fixed to disjoint bilingual pilot documents."""

import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

import links
from data import PANEL, TOKENIZER, check, sha
from evaluate import DOMAINS, panel
from .development import _diag_values, _region_metric, _tensor, slot_logits

VERSION = "icml2027-development-linked-v1"
TASKS = ("span", "related", "math", "update")
LANGUAGES = DOMAINS[:2]
LINKS = "f2378d134fd035b50c819b619f83b26f0585831a4f0ab4a6ae20aacc7f8ea131"
BINDINGS = "1095113ea939dfaf1c5447d24951eaf89c2c5bc457091ba0a589aa7a8238ffcb"


def _inventory():
    # Pilot binding probes use documents 0..19. Reserve a separate disjoint slice.
    return [(d, j, TASKS[(j - 20) % 4]) for d in range(2) for j in range(20, 36)]


def _fingerprint(tokens, annotations):
    h = hashlib.sha256(np.ascontiguousarray(tokens, dtype="<u4"))
    h.update(json.dumps(annotations, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def _commitment(records):
    return hashlib.sha256("".join(r["fingerprint"] for r in records).encode()).hexdigest()


def documents(root, rank, world):
    """Use only the published development release and tokenizer."""
    from tokenizers import Tokenizer

    check(0 <= rank < world and sha(links.__file__) == LINKS, "linked generator changed")
    path = root.parent / "hl-next16/raw/tokenizer.json"
    check(sha(path) == TOKENIZER, "tokenizer changed")
    tokenizer = Tokenizer.from_file(str(path))
    dev = panel(root)
    for ordinal, (d, j, task) in enumerate(_inventory()):
        if ordinal % world != rank:
            continue
        name = LANGUAGES[d]
        meta = dict(source=("en_cc", "zh_cc")[d], doc=f"{VERSION}/{name}/{j}/{task}")
        tokens, active, annotations = links.link(dev[d, j, :16384], task, meta, tokenizer)
        check(
            len(active) == len(annotations) == 16 and max(tokens) < 248070,
            "linked development data",
        )
        for (a, b), ann in zip(active, annotations, strict=True):
            check(
                (a, b) == ann["answer"]
                and a % 32 == 0
                and 3 <= b - a <= 4
                and ann["query_start"] - max(ann["evidence"]) > 4096
                and all(v % 128 == 0 for v in ann["evidence"]),
                "invalid linked answer",
            )
        identity = dict(domain=name, id=j, task=task, fingerprint=_fingerprint(tokens, annotations))
        yield identity, tokens, annotations


def required_pages(task, evidence):
    check(task in TASKS and len(evidence) == (1 if task == "span" else 2), "evidence inventory")
    return [p // 16 for p in (evidence[-1:] if task == "update" else evidence)]


def forced_pairs(task, evidence, selected, count, seed):
    """Expose all required pages, keeping an identical companion on single-page tasks."""
    need = required_pages(task, evidence)
    forbidden = {p // 16 for p in evidence}
    check(
        min(need) >= 0 and max(need) < count - 1 and len(set(need)) == len(need),
        "evidence position",
    )
    companion = []
    if len(need) == 1:
        companion = [next(i for i in [*selected, count - 2] if i >= 0 and i not in forbidden)]
    rng = np.random.default_rng(seed)
    pool = [i for i in range(count - 1) if i not in forbidden and i not in selected + companion]
    wrong = rng.choice(pool, len(need), replace=False).tolist()
    return dict(oracle=need + companion, wrong=wrong + companion)


def _read(m, state, seed, mode, forced=None):
    """Prepare exactly the live, unrevealed prediction block. No target argument."""
    count = state[4].size(1)
    y = torch.full((1, 1, 32), m.cfg.mask_id, dtype=torch.long, device=m.bos.device)
    rot = m.rotation(y, count * 16)
    diag = {}
    research = hasattr(m.cfg, "decoder")
    check((mode == "learned") == (forced is None), "unregistered intervention")
    if research:
        if forced is not None:
            diag["force"] = y.new_tensor(forced).view(1, 1, 2)
        plan, bank, chosen, _, _ = m.prepare(
            y, rot, False, False, state, diagnostics=diag, seeds=seed, read_only=True
        )
        pair = chosen[0, 0].tolist()
        if forced is not None:
            check(pair == forced, "unsupported forced memory")
    else:
        # Pilot auxiliary output exposes shortlist IDs. No teacher labels are computed.
        plan, bank, chosen, aux, _ = m.prepare(y, rot, False, True, state, diagnostics=diag)
        pair = chosen[0, 0].tolist()
        diag["shortlist"] = aux[1]
        if forced is not None:
            from .interventions import read_bank

            bank = read_bank(state, [count - 1, *forced], mode)
            pair = forced
    valid = [i for i in pair if i >= 0]
    check(
        len(set(valid)) == len(valid) <= 2 and all(i < count - 1 for i in valid), "noncausal pair"
    )
    info = dict(
        regions=_diag_values(diag, "regions"), shortlist=_diag_values(diag, "shortlist"), pages=pair
    )
    return (rot, plan, bank), info


def _predict(m, prepared, seed, *, copy=True):
    """Same greedy reveal order as predict, ending AR after four emitted slots."""
    y = torch.full((1, 1, 32), m.cfg.mask_id, dtype=torch.long, device=m.bos.device)
    rng = torch.Generator(device=y.device).manual_seed(seed)
    ar = getattr(m.cfg, "decoder", "diffusion") == "ar"
    ok = torch.ones((), device=y.device, dtype=torch.bool)
    for k in range(4):
        t = 1 if ar else 4 - k
        h, _, mass = m.denoise(y, y.new_full((1, 1), t), *prepared)
        ok.logical_and_(torch.isfinite(mass).all())
        if k == 0:
            first = slot_logits(m, h, prepared[2], (slice(None), 0, 0), copy=copy)
            masked = None if ar else slot_logits(m, h, prepared[2], (0, 0, slice(0, 4)), copy=copy)
        if ar:
            logits = slot_logits(m, h, prepared[2], (slice(None), 0, k), copy=copy)
            y[:, 0, k] = logits.argmax(-1)
        else:
            mask = (y == m.cfg.mask_id) & (
                torch.rand(y.shape, device=y.device, generator=rng) < 1 / t
            )
            logits = slot_logits(m, h, prepared[2], mask, copy=copy)
            if len(logits):
                y[mask] = logits.argmax(-1)
        ok.logical_and_(torch.isfinite(logits).all())
    check(bool(ok) and bool((y[0, 0, :4] < m.cfg.text_vocab).all()), "invalid linked generation")
    return y[0, 0, :4], first, masked


def _score(m, prepared, seed, target, stale, *, copy=True):
    # Finish the entire deployed prediction before exposing any true answer token.
    predicted, first, masked = _predict(m, prepared, seed, copy=copy)
    n = len(target)
    y = torch.full((1, 1, 32), m.cfg.mask_id, dtype=torch.long, device=m.bos.device)
    preds = [first]
    for k in range(1, n):
        y[0, 0, k - 1] = target[k - 1]
        t = 1 if masked is None else 4
        h, _, _ = m.denoise(y, y.new_full((1, 1), t), *prepared)
        preds.append(slot_logits(m, h, prepared[2], (slice(None), 0, k), copy=copy))
    causal = F.cross_entropy(torch.cat(preds), target, reduction="none")
    check(bool(torch.isfinite(causal).all()), "nonfinite linked causal NLL")
    result = dict(
        first_nll=float(causal[0]),
        causal_nll=float(causal.mean()),
        first=int(first.argmax(-1) == target[0]),
        exact=int((predicted[:n] == target).all()),
    )
    if masked is not None:
        loss = F.cross_entropy(masked[:n], target)
        check(bool(torch.isfinite(loss)), "nonfinite linked masked loss")
        result["masked_nll"] = float(loss)
    if stale is not None:
        result["stale"] = int((predicted == stale).all())
    return result


@torch.no_grad()
def score_document(m, tokens, annotations, task, seed, oracle=False, *, head_off=False):
    check(not m.training, "switch to eval mode")
    check(not head_off or getattr(m.cfg, "copy_dim", 0), "head-off requires a copy model")
    if oracle:
        check(
            getattr(m.cfg, "correction", None) != "evicted"
            and getattr(m.cfg, "retrieval", None) != "none",
            "forced reads require a complete archive and active sparse path",
        )
    state = None
    cursor = 0
    rows = []
    for q, ann in enumerate(annotations):
        a, b = ann["answer"]
        check(
            cursor < a and a % 32 == 0 and 3 <= b - a <= 4 and b <= len(tokens), "unaligned answer"
        )
        # Only preceding clean tokens (including earlier gold answers) are committed.
        context = _tensor(m, tokens[None, cursor:a])
        state = m.commit(context, state)
        cursor = a
        prepared, route = _read(m, state, seed + q, "learned")
        target = _tensor(m, tokens[a:b])
        evidence = ann["evidence"]
        stale = _tensor(m, tokens[evidence[0] + 8 : evidence[0] + 12]) if task == "update" else None
        required = required_pages(task, evidence)
        results = {}

        def measurements(mode, read):
            results[mode] = _score(m, read, seed + q, target, stale)
            if head_off:
                # Change the readout only. Both branches share the actual bank
                # object, prefix plan, route and reveal RNG. No second lookup.
                results[mode + "_head_off"] = _score(m, read, seed + q, target, stale, copy=False)

        measurements("learned", prepared)
        if oracle:
            pairs = forced_pairs(task, evidence, route["pages"], a // 16, seed + q + 100000)
            for mode, pair in pairs.items():
                bank, _ = _read(m, state, seed + q, mode, pair)
                measurements(mode, bank)
        rows.append(
            dict(
                query=q,
                tokens=b - a,
                pages=len(required),
                selected=sum(i in route["pages"] for i in required),
                shortlist=sum(i in route["shortlist"] for i in required),
                region=sum(i // 8 in route["regions"] for i in required),
                stale_page=int(task == "update" and evidence[0] // 16 in route["pages"]),
                **results,
            )
        )
    return rows


def linked_evaluate(m, root, rank, world, oracle=False, *, head_off=False):
    records = []
    for identity, tokens, annotations in documents(root, rank, world):
        seed = 210000 + LANGUAGES.index(identity["domain"]) * 10000 + identity["id"] * 100
        rows = score_document(
            m, tokens, annotations, identity["task"], seed, oracle, head_off=head_off
        )
        records.append(dict(**identity, answers=rows))
    return dict(
        protocol=VERSION,
        split="development",
        panel=PANEL,
        tokenizer=TOKENIZER,
        rank=rank,
        world=world,
        decoder=getattr(m.cfg, "decoder", "diffusion"),
        region_metric=_region_metric(m),
        oracle=oracle,
        head_off=head_off,
        records=records,
    )


def _summary(records, modes, decoder):
    rows = [r for doc in records for r in doc["answers"]]
    n = len(rows)
    tokens = sum(r["tokens"] for r in rows)
    pages = sum(r["pages"] for r in rows)
    complete = [r for r in rows if r["selected"] == r["pages"]]
    updates = [r for r in rows if "stale" in r["learned"]]
    scores = dict(
        documents=len(records),
        queries=n,
        tokens=tokens,
        required_pages=pages,
        region_recall=sum(r["region"] for r in rows) / pages,
        shortlist_recall=sum(r["shortlist"] for r in rows) / pages,
        page_recall=sum(r["selected"] for r in rows) / pages,
        complete_hits=len(complete),
        hit_all=len(complete) / n,
        exact_given_all=(
            sum(r["learned"]["exact"] for r in complete) / len(complete) if complete else None
        ),
    )
    if updates:
        scores["stale_page_rate"] = sum(r["stale_page"] for r in updates) / len(updates)
    for mode in modes:
        result = scores[mode] = {
            k: sum(r[mode][k] for r in rows) / n for k in ("first", "exact", "first_nll")
        }
        for metric in ("causal_nll", "masked_nll") if decoder == "diffusion" else ("causal_nll",):
            result[metric] = sum(r[mode][metric] * r["tokens"] for r in rows) / tokens
        if updates:
            result["stale_rate"] = sum(r[mode]["stale"] for r in updates) / len(updates)
        check(all(np.isfinite(v) and v >= 0 for v in result.values()), "nonfinite linked score")
    return scores


def _paired(records, decoder, oracle, head_off):
    # A draw resamples all 16 queries from a document together, within task and language.
    groups = [
        [r for r in records if r["domain"] == d and r["task"] == k]
        for d in LANGUAGES
        for k in TASKS
    ]
    ids = np.random.default_rng(42).integers(0, 4, size=(8, 10000, 4))
    pairs = {}
    routes = ("learned", "oracle", "wrong") if oracle else ("learned",)
    contrasts = [("learned", "oracle"), ("wrong", "oracle")] if oracle else []
    if head_off:
        contrasts.extend((mode + "_head_off", mode) for mode in routes)
    metrics = ["causal_nll", "first_nll", "exact"]
    if decoder == "diffusion":
        metrics.append("masked_nll")

    def sample(x):
        return x[np.arange(8)[:, None, None], ids].sum((0, 2))

    for metric in metrics:

        def weight(row):
            return row["tokens"] if metric in ("causal_nll", "masked_nll") else 1

        counts = np.array(
            [[sum(weight(r) for r in doc["answers"]) for doc in docs] for docs in groups]
        )
        denominator = sample(counts)
        for left, right in contrasts:
            diffs = np.array(
                [
                    [
                        sum(
                            (r[left][metric] - r[right][metric]) * weight(r) for r in doc["answers"]
                        )
                        for doc in docs
                    ]
                    for docs in groups
                ]
            )
            ci = np.quantile(sample(diffs) / denominator, [0.025, 0.975])
            pairs[f"{left}_minus_{right}_{metric}"] = dict(
                estimate=float(diffs.sum() / counts.sum()), ci95=ci.tolist()
            )
    return pairs


def linked_aggregate(parts):
    first = parts[0]
    decoder = first["decoder"]
    oracle = first["oracle"]
    head_off = first.get("head_off", False)
    identity = dict(
        protocol=VERSION,
        split="development",
        panel=PANEL,
        tokenizer=TOKENIZER,
        world=len(parts),
        decoder=decoder,
        region_metric=first["region_metric"],
        oracle=oracle,
    )
    check(
        type(oracle) is bool
        and type(head_off) is bool
        and all(p.get("head_off", False) == head_off for p in parts)
        and decoder in ("diffusion", "ar")
        and sorted(p["rank"] for p in parts) == list(range(len(parts)))
        and all(all(p[k] == v for k, v in identity.items()) for p in parts),
        "mismatched linked panel",
    )
    records = sorted(
        [r for part in parts for r in part["records"]],
        key=lambda r: (LANGUAGES.index(r["domain"]), r["id"]),
    )
    check(
        [(LANGUAGES.index(r["domain"]), r["id"], r["task"]) for r in records] == _inventory()
        and _commitment(records) == BINDINGS,
        "changed development bindings",
    )
    modes = ("learned", "oracle", "wrong") if oracle else ("learned",)
    if head_off:
        modes += tuple(mode + "_head_off" for mode in modes)
    for doc in records:
        check([r["query"] for r in doc["answers"]] == list(range(16)), "missing linked answer")
        for r in doc["answers"]:
            check(
                r["tokens"] in (3, 4)
                and r["pages"] == (2 if doc["task"] in ("math", "related") else 1)
                and all(0 <= r[k] <= r["pages"] for k in ("selected", "shortlist", "region")),
                "linked counts",
            )
            for mode in modes:
                a = r[mode]
                check(
                    a["exact"] in (0, 1)
                    and a["first"] in (0, 1)
                    and (doc["task"] == "update") == ("stale" in a)
                    and (decoder == "diffusion") == ("masked_nll" in a)
                    and all(np.isfinite(v) and v >= 0 for v in a.values()),
                    "invalid linked metric",
                )
    overall = _summary(records, modes, decoder)
    check(overall["tokens"] == 1999, "answer inventory")
    return dict(
        **identity,
        bindings=BINDINGS,
        overall=overall,
        tasks={k: _summary([r for r in records if r["task"] == k], modes, decoder) for k in TASKS},
        languages={
            d: _summary([r for r in records if r["domain"] == d], modes, decoder) for d in LANGUAGES
        },
        head_off=head_off,
        paired=_paired(records, decoder, oracle, head_off) if oracle or head_off else {},
        records=records,
    )
