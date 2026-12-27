"""Bilingual retrieval diagnostic on two development streams. No promotion gate."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from laland.hl_checkpoint import model_at, publish
from laland.hl_config import digest
from laland.hl_evaluate import finite
from probe import LENGTH, check, panel, sha

PAGES = tuple(range(2, 31, 4))
CAPS = (4096, LENGTH)


def examples(doc):
    original = doc[0, :LENGTH].clone()
    prefix = original.tolist()
    keys, answers = [], []
    # The withheld suffix supplies natural key/continuation pairs for this probe.
    for start in range(LENGTH, doc.shape[1] - 11, 12):
        key = doc[0, start : start + 8].tolist()
        answer = doc[0, start + 8 : start + 12].tolist()
        if key in keys or answer in answers:
            continue
        if any(prefix[i : i + len(x)] == x for x in (key, answer) for i in range(len(prefix))):
            continue
        keys.append(key)
        answers.append(answer)
        if len(keys) == len(PAGES):
            break
    check(len(keys) == len(PAGES), "missing key-answer pairs")
    inserted = original.clone()
    for page, key, answer in zip(PAGES, keys, answers, strict=True):
        inserted[page * 128 : page * 128 + 12] = torch.tensor(key + answer)
    evidence = inserted.tolist()
    for key, answer in zip(keys, answers, strict=True):
        for pat in (key, answer):
            check(sum(evidence[i : i + len(pat)] == pat for i in range(LENGTH)) == 1, "ambiguous")
    return (original, inserted), torch.tensor(keys), torch.tensor(answers)


def query(pair, state, keys, answers, cap):
    # End the eight-token query on the last stride-eight anchor.
    batch = state.select([0] * len(keys))
    h, s, _, _ = pair.hidden(keys, batch)
    check(s.position == cap - 7 and finite(s), "invalid query state")
    result = {}
    if pair.history:
        check((s.anchors - 1) * 8 == cap - 8, "wrong read anchor")
        ranked = s.selected[:, -1]
        check(ranked.shape == (len(keys), 4), "wrong rank count")
        check(((ranked >= 0) & (ranked < cap // 128 - 1)).all(), "unavailable page")
        result["hits"] = int((ranked == torch.tensor(PAGES)[:, None]).any(1).sum())
    predictions = []
    for i in range(4):
        scores = F.linear(h[:, -1], pair.low.text_weight)
        check(torch.isfinite(scores).all(), "nonfinite scores")
        predictions.append(scores.argmax(-1))
        if i < 3:
            h, s, _, _ = pair.hidden(predictions[-1][:, None], s)
    match = torch.stack(predictions, 1) == answers
    result["first"] = int(match[:, 0].sum())
    result["exact"] = int(match.all(1).sum())
    return result


@torch.inference_mode()
def run(pair, doc):
    conditions, keys, answers = examples(doc)
    result = {}
    for kind, prefix in zip(("removed", "inserted"), conditions, strict=True):
        s = pair.initial(1)
        for cap in CAPS:
            # Use a fork for the query. The longer prompt has no trace of the shorter query.
            for chunk in prefix[s.position : cap - 15].split(512):
                _, s, _, _ = pair.hidden(chunk[None], s)
            check(s.position == cap - 15 and finite(s), "incomplete prefix")
            result.setdefault(str(cap), {})[kind] = query(pair, s, keys, answers, cap)
            print(cap, kind, result[str(cap)][kind], flush=True)
    return result


def main(args):
    data, _ = panel(args.store, args.raw, with_tail=True)
    audit = json.loads(args.audit.read_text())
    result = {}
    for name, path in (("hl", args.hl), ("low", args.low)):
        pair, m = model_at(path)
        check(digest(m) == audit[name]["manifest"], "checkpoint mismatch")
        check(m["run"]["data"] == sha(args.store / "manifest.json"), "wrong data")
        check((pair.config["stride"], pair.config["page"]) == (8, 16), "wrong layout")
        check(pair.history == (name == "hl"), "wrong history setting")
        result[name] = {}
        for lang in ("english", "chinese"):
            print(name, lang, flush=True)
            result[name][lang] = run(pair, data[lang])
        del pair
    publish(args.out, dict(queries_per_language=len(PAGES), pages=PAGES, counts=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("store", "raw", "audit", "hl", "low", "out"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
