"""Paired constructed-stream diagnostic. One isolated process per rank. No promotion."""

import argparse, hashlib, json, math, os, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from laland import hl_memory
from laland.hl_checkpoint import model_at, publish
from laland.hl_config import digest
from laland.hl_evaluate import finite
from laland.data import checksum

CAP = 524288
PAGE = 128
HALF = 262144
DOMAINS = ("english", "chinese")
SPECS = {"A": ("low", False), "B": ("slow", False), "C": ("slow", True), "D": ("iterative", True)}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def prompts(docs, cap=CAP):
    """Use disjoint document tails for key/value probes. Original text is the removal control."""
    plain = docs[:, :16384].reshape(-1)[:cap].copy()
    require(len(plain) == cap and cap % PAGE == 0 and cap >= 4096, "insufficient prefix")
    pages = [int((j + 0.5) / 10 * (cap // PAGE - 2)) for j in range(10)]
    raw = plain.tobytes()
    extra = docs[:, 16384:].flatten()
    patterns = []
    accepted = []
    altered = plain.copy()
    for start in range(0, len(extra) - 11, 12):
        t = extra[start : start + 12]
        k, v = t[:8].tobytes(), t[8:].tobytes()
        if k in raw or v in raw or v in k or len(set(t.tolist())) < 7:
            continue
        if any(x in k + v or k in x or v in x for x in patterns):
            continue
        at = pages[len(accepted)] * PAGE
        altered[at : at + 12] = t
        # Check the actual splices too. A new pattern can cross a page boundary.
        candidate = altered.tobytes()
        if any(candidate.count(x) != 1 for x in patterns + [k, v]):
            altered[at : at + 12] = plain[at : at + 12]
            continue
        patterns.extend([k, v])
        accepted.append(t)
        if len(accepted) == 10:
            break
    require(len(accepted) == 10, "not enough unique keys")
    raw = altered.tobytes()
    require(all(raw.count(x) == 1 for x in patterns), "repeated pattern")
    return plain, altered, np.stack(accepted), pages


@contextmanager
def force_page(targets):
    """Replace only the final anchor's read by a single eligible page."""
    original = hl_memory.select_pages
    calls = []

    def select(q, keys, available, capacity, k, tile=128):
        require(
            q.shape[1] == 1 and len(available) == 1 and len(targets) == len(q), "unexpected anchor"
        )
        n = int(available[0])
        require(all(max(0, n - capacity) <= p < n for p in targets), "future or expired page")
        ids = torch.full((len(q), 1, k), -1, dtype=torch.long, device=q.device)
        ids[:, 0, 0] = torch.tensor(targets, device=q.device)
        calls.append(1)
        return ids

    hl_memory.select_pages = select
    try:
        yield
        require(len(calls) == 1, "expected one controlled read")
    finally:
        hl_memory.select_pages = original


def logits(pair, h):
    with torch.autocast(h.device.type, enabled=False):
        z = F.linear(h[:, -1].float(), pair.low.text_weight.float())
    require(torch.isfinite(z).all(), "bad logits")
    return z


def question(pair, state, kv, pages, cap, mode):
    # Query positions cap-15 through cap-8. This crosses exactly one read anchor.
    s = state.select([0] * len(pages))
    if mode in ("correct", "wrong"):
        targets = pages if mode == "correct" else pages[1:] + pages[:1]
        with force_page(targets):
            h, s, _, _ = pair.hidden(kv[:, :8], s)
    else:
        h, s, _, _ = pair.hidden(
            kv[:, :8], s, control="no_history" if mode == "archive_off" else None
        )
    require(s.position == cap - 7 and finite(s), "bad query stream")
    selected = None
    if pair.history and mode != "archive_off":
        require((s.anchors - 1) * 8 == cap - 8, "misaligned read")
        selected = s.selected[:, -1].tolist()
        if mode in ("correct", "wrong"):
            require([x[0] for x in selected] == targets, "forced page mismatch")
    z = logits(pair, h)
    nll = F.cross_entropy(z, kv[:, 8], reduction="none").tolist()
    pred = [z.argmax(-1)]
    for _ in range(3):
        h, s, _, _ = pair.hidden(pred[-1][:, None], s)
        pred.append(logits(pair, h).argmax(-1))
    good = (torch.stack(pred, 1) == kv[:, 8:]).tolist()
    result = []
    for i, p in enumerate(pages):
        # Conservative distance from the end of the evidence to the first query token.
        gap = cap - 15 - (p * PAGE + 12)
        row = dict(
            depth=i, gap=gap, first=int(good[i][0]), exact=int(all(good[i])), first_nll=nll[i]
        )
        if selected is not None:
            row.update(
                eligible=int(p >= cap // PAGE - 1 - pair.high.archive.capacity),
                hit=int(p in selected[i]),
            )
        result.append(row)
    return result


@torch.inference_mode()
def run(pair, device, docs, cap, inserted, capacity, chunk=2048):
    require(chunk % 8 == 0, "misaligned chunk")
    plain, altered, queries, pages = prompts(docs, cap)
    ids = torch.tensor((altered if inserted else plain).astype("int64"), device=device)
    kv = torch.tensor(queries.astype("int64"), device=device)
    pair.high.archive.capacity = capacity
    s = pair.initial(1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for part in ids[: cap - 15].split(chunk):
            _, s, _, _ = pair.hidden(part[None], s)
            require(finite(s), "nonfinite state")
        require(s.position == cap - 15, "prefix incomplete")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        modes = ["normal"]
        if pair.history and capacity >= cap // PAGE:
            modes += ["correct", "wrong", "archive_off"]
        answers = {m: question(pair, s, kv, pages, cap, m) for m in modes}
        require(s.position == cap - 15, "query contaminated prefix")
        # Continue the unqueried stream to exactly the advertised cap.
        _, s, _, _ = pair.hidden(ids[None, cap - 15 :], s)
        require(s.position == cap and finite(s), "stream incomplete")
        size = 0 if s.keys is None else s.keys.size(1)
        require(size == (min(cap // PAGE, capacity) if pair.history else 0), "wrong cache size")
    return dict(
        length=s.position,
        prompt_tokens=cap - 7,
        cache_pages=size,
        prefix_positions_s=(cap - 15) / elapsed,
        peak_reserved_gib=(
            torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0
        ),
        answers=answers,
    )


def worker(panel, root, out, arm, rank):
    require(int(os.environ["WORLD_SIZE"]) == 8 and 0 <= rank < 8, "expected eight ranks")
    check = panel / "panel.u32"
    require(
        checksum(check) == "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2",
        "changed panel",
    )
    lang, rep, inserted = rank // 4, (rank // 2) % 2, rank % 2
    docs = np.fromfile(check, dtype="<u4").reshape(4, 64, 16896)[lang, rep * 32 : rep * 32 + 32]
    path = root / arm / "train"
    summary = json.loads((path / "summary.json").read_text())
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(
        71.25 * 2**30 / torch.cuda.get_device_properties(device).total_memory, device
    )
    pair, m = model_at(path / "step-00001250", device)
    require(
        m["step"] == 1250
        and digest(m) == summary["checkpoint"]
        and (pair.variant, pair.history) == SPECS[arm],
        "wrong model",
    )
    require(
        m["run"]["seed"] == 42
        and m["run"]["branch"] == 954
        and pair.config["stride"] * pair.config["page"] == PAGE,
        "recipe",
    )
    for capacity in [1024, 4096] if pair.history else [1024]:
        result = run(pair, device, docs, CAP, inserted, capacity)
        result.update(
            arm=arm,
            capacity=capacity,
            inserted=inserted,
            lang=DOMAINS[lang],
            rep=rep,
            manifest=digest(m),
        )
        publish(out / f"{arm}-{rank}-{capacity}.json", result)
        print(arm, rank, capacity, result["length"], result["prefix_positions_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("panel", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("arm", choices=SPECS)
    a = p.parse_args()
    worker(a.panel, a.root, a.out, a.arm, int(os.environ["LOCAL_RANK"]))
