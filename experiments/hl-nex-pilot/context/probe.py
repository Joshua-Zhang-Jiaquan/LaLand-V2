"""Same-target context sensitivity of frozen Nex-N3 pilot models, development only."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import torch
from torch.nn import functional as F
from laland.hl_checkpoint import model_at, publish
from laland.hl_config import digest
from laland.hl_data import domain
from laland.hl_evaluate import finite

LENGTH = 16384
TARGETS = 256
DOMAINS = ("english", "chinese", "math", "qa")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel(store, raw, *, with_tail=False):
    info = json.loads((store / "manifest.json").read_text())
    ledger = store / "ledger.sqlite"
    check(sha(ledger) == info["ledger"], "changed ledger")
    check(sha(raw / "input.json") == info["manifest"], "changed input")
    files = {
        s["id"]: raw / s["path"] for s in json.loads((raw / "input.json").read_text())["shards"]
    }
    db = sqlite3.connect(ledger.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
    rows = db.execute(
        """
        SELECT src,shard,start,length,content FROM docs
        WHERE split='dev' AND reason='' AND masks='[]' AND length>=?
          AND doc IN (SELECT doc FROM pieces WHERE split='dev')
        ORDER BY length,content
    """,
        (LENGTH,),
    )
    data, counts = {}, dict.fromkeys(DOMAINS, 0)
    for src, shard, start, length, content in rows:
        name = domain(src)
        counts[name] += 1
        if name in data:
            continue
        ids = np.fromfile(files[shard], dtype="<u4", offset=4 * start, count=length)
        check(len(ids) == length and hashlib.sha256(ids).hexdigest() == content, "changed document")
        data[name] = torch.tensor(ids[: None if with_tail else LENGTH].astype("int64"))[None]
    db.close()
    check(set(data) == set(DOMAINS), "missing domain")
    return data, counts


@torch.inference_mode()
def score(pair, ids, width, control=None):
    # All runs end on the same 256 labels. The last input is unused for scoring.
    tokens = ids[:, -width:]
    state = pair.initial(1)
    for x in tokens.split(512, dim=1):
        h, state, _, _ = pair.hidden(x, state, control=control)
        check(finite(state), "nonfinite cache")
    check(state.position == width, "incomplete context")
    logits = F.linear(h[0, -TARGETS - 1 : -1], pair.low.text_weight)
    loss = F.cross_entropy(logits, ids[0, -TARGETS:], reduction="none")
    check(loss.numel() == TARGETS and torch.isfinite(loss).all(), "invalid loss")
    return loss.double().mean().item()


def main(args):
    data, counts = panel(args.store, args.raw)
    print("eligible", counts, flush=True)
    audit = json.loads(args.audit.read_text())
    results = {}
    for arm, path in (("hl", args.hl), ("low", args.low)):
        pair, meta = model_at(path)
        run = meta["run"]
        check(digest(meta) == audit[arm]["manifest"], "wrong checkpoint")
        check(
            run["data"] == sha(args.store / "manifest.json") and meta["step"] == 3815, "wrong data"
        )
        check(run["variant"] == {"hl": "iterative", "low": "low"}[arm], "wrong arm")
        for mode in [arm, "no_history"] if arm == "hl" else [arm]:
            results[mode] = {}
            for name in DOMAINS:
                values = results[mode][name] = {}
                for width in [LENGTH] if mode == "no_history" else [512, 4096, LENGTH]:
                    values[str(width)] = score(
                        pair, data[name], width, "no_history" if mode == "no_history" else None
                    )
                    print(mode, name, width, values[str(width)], flush=True)
        del pair
    for mode, domains in results.items():
        domains["macro"] = {
            w: math.fsum(domains[d][w] for d in DOMAINS) / len(DOMAINS) for w in domains["english"]
        }
    publish(
        args.out,
        dict(
            eligible=counts,
            targets_per_document=TARGETS,
            selected_per_domain=1,
            precision="CPU FP32",
            ce=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("store", "raw", "audit", "hl", "low", "out"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
