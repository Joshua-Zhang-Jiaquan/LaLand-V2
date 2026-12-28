"""Eight independent ranks. Frozen development CE and paired evidence controls."""

import json, os, sys, math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from laland.hl_checkpoint import model_at, publish
from laland.hl_config import digest
from laland.hl_evaluate import finite
from panel import sha, read, check

DOMAINS = ("english", "chinese", "math", "qa")


def evidence(doc, cap, j):
    # Four disjoint suffix continuations and two keys, following the pilot protocol.
    raw = doc[:16384].tobytes()
    for t in range(16384, 16896 - 27, 4):
        a, b, c, d, e = np.split(doc[t : t + 28], [8, 12, 16, 20])
        if len(set(x.tobytes() for x in (a, b, c, d, e))) != 5:
            continue
        if any(x.tobytes() in raw for x in (a, b, c, d, e)):
            continue
        if any(x.tobytes() in a.tobytes() + e.tobytes() for x in (b, c, d)):
            continue
        break
    else:
        raise ValueError("ambiguous key")
    page = int((j % 10 + 0.5) / 10 * (cap // 128 - 2))
    pos = 128 * page
    x = np.tile(doc[: cap - 7], (6, 1))
    x[:, -8:] = a
    x[0, pos : pos + 12] = np.r_[a, b]
    for row, old, new in [(2, b, c), (4, c, b)]:
        x[row : row + 2, pos : pos + 12] = np.r_[a, old]
        x[row : row + 2, cap - 256 : cap - 244] = np.r_[e, d]
        x[row : row + 2, cap - 128 : cap - 116] = np.r_[a, new]
        x[row + 1, -8:] = e
    return x, np.stack([b, b, c, d, b, d]), page


def select_trials(docs):
    selected = []
    for i, doc in enumerate(docs):
        try:
            evidence(doc, 16384, len(selected))
        except ValueError as e:
            if str(e) != "ambiguous key":
                raise
            continue
        selected.append(i)
        if len(selected) == 20:
            return selected
    raise ValueError("not enough distinct queries")


def stream(pair, ids, control=None):
    state = pair.initial(len(ids))
    for chunk in ids.split(1024, dim=1):
        h, state, _, _ = pair.hidden(chunk, state, control=control)
    check(finite(state) and state.position == ids.size(1))
    return h, state


def score(pair, ids, control=None):
    h, _ = stream(pair, ids, control)
    vals = []
    for hidden, labels in zip(h[:, -257:-1], ids[:, -256:], strict=True):
        logits = F.linear(hidden, pair.low.text_weight).float()
        vals.append(F.cross_entropy(logits, labels))
    loss = torch.stack(vals)
    check(torch.isfinite(loss).all() and (loss > 0).all())
    return loss.tolist()


def retrieve(pair, doc, cap, j, device):
    x, y, page = evidence(doc, cap, j)
    h, state = stream(pair, torch.as_tensor(x.astype("int64"), device=device))
    out = {}
    if pair.history:
        check((state.anchors - 1) * 8 == cap - 8)
        ranked = state.selected[0, -1].tolist()
        check(len(set(ranked)) == 4 and all(0 <= p < cap // 128 - 1 for p in ranked))
        out["hits"] = int(page in ranked)
    pred = []
    for i in range(4):
        logits = F.linear(h[:, -1], pair.low.text_weight)
        check(torch.isfinite(logits).all())
        pred.append(logits.argmax(-1))
        if i < 3:
            h, state, _, _ = pair.hidden(pred[-1][:, None], state)
    good = (torch.stack(pred, 1).cpu().numpy() == y).all(1)
    out.update(
        exact=int(good[0]),
        removed=int(good[1]),
        latest=int(good[2] and good[4]),
        unrelated=int(good[3] and good[5]),
    )
    return out


@torch.inference_mode()
def worker(panel, out, root, pin):
    rank = int(os.environ["LOCAL_RANK"])
    check(int(os.environ["WORLD_SIZE"]) == 8 and sha(panel / "release.json") == pin)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(
        71.25 * 2**30 / torch.cuda.get_device_properties(rank).total_memory, rank
    )
    rel = read(panel / "release.json")
    check(rel["split"] == "dev" and sha(panel / "panel.u32") == rel["sha256"])
    data = np.fromfile(panel / "panel.u32", dtype="<u4").reshape(4, 64, 16896)
    audit = read(root / "audit3815.json")
    for arm, path in [("low", "b03/low"), ("hl", "h02/iterative")]:
        pair, m = model_at(root / path / "step-00003815", device)
        check(digest(m) == audit[arm]["manifest"] and m["run"]["data"] == rel["store"])
        for d, name in enumerate(DOMAINS):
            values = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for j in range(rank * 8, rank * 8 + 8, 2):
                    ids = torch.tensor(data[d, j : j + 2, :16384].astype("int64"), device=device)
                    for w in (512, 4096, 16384):
                        values.setdefault(str(w), []).extend(score(pair, ids[:, -w:]))
                    if pair.history:
                        values.setdefault("archive_off", []).extend(score(pair, ids, "no_history"))
                trials = {}
                if d < 2:
                    chosen = select_trials(data[d])
                    for w in (4096, 16384):
                        trials[str(w)] = {
                            str(j): retrieve(pair, data[d, chosen[j]], w, j, device)
                            for j in range(rank, 20, 8)
                        }
            publish(out / f"{arm}-{name}-{rank}.json", dict(ce=values, recall=trials))
            print(rank, arm, name, flush=True)
        del pair
        torch.cuda.empty_cache()


def aggregate(out):
    res = {}
    for arm in ("hl", "low"):
        res[arm] = {}
        for d, name in enumerate(DOMAINS):
            parts = [read(out / f"{arm}-{name}-{i}.json") for i in range(8)]
            v = res[arm][name] = dict(ce={}, recall={})
            for key in parts[0]["ce"]:
                scores = [x for part in parts for x in part["ce"][key]]
                check(len(scores) == 64 and all(math.isfinite(x) and x > 0 for x in scores))
                v["ce"][key] = math.fsum(scores) / 64
            if d < 2:
                for w in ("4096", "16384"):
                    rows = {j: t for p in parts for j, t in p["recall"][w].items()}
                    check(set(rows) == set(map(str, range(20))))
                    v["recall"][w] = {k: sum(t[k] for t in rows.values()) for k in rows["0"]}
    publish(out / "summary.json", res)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        aggregate(Path(sys.argv[1]))
    else:
        worker(*map(Path, sys.argv[1:4]), sys.argv[4])
