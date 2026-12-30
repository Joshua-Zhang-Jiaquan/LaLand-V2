"""Bind a paired development probe to seven separate greedy continuations."""

from hashlib import sha256
from math import isfinite
import torch
from torch.nn import functional as F

from query_replay.binding import LANGUAGES, require
from .routes import ARMS, LIVE, POOL, generate, oracles, validate

HISTORIES = ("intact", "removed")


def inputs(docs):
    from evaluate import DOMAINS, probe

    require(tuple(DOMAINS[:2]) == LANGUAGES, "Unexpected panel order")
    for d, language in enumerate(LANGUAGES):
        for j in range(20):
            prompts, answers, pos = probe(docs[d, j], 16384, j, 4200 + 100 * d + j)
            require(
                prompts.shape == (4, 16352)
                and answers.shape == (4, 4)
                and (answers[0] == answers[1]).all()
                and pos % 128 == 0
                and 0 <= pos // 16 < POOL
                and (prompts[0, pos : pos + 8] == prompts[0, -8:]).all()
                and (prompts[0, pos + 8 : pos + 12] == answers[0]).all()
                and (prompts[0, :pos] == prompts[1, :pos]).all()
                and (prompts[0, pos + 12 :] == prompts[1, pos + 12 :]).all()
                and (prompts[0, pos : pos + 12] != prompts[1, pos : pos + 12]).any(),
                "Different prompt or removal",
            )
            key = dict(
                language=language,
                index=j,
                target=int(pos // 16),
                seed=9000 + d * 20 + j,
                digest=sha256(prompts[:2].tobytes() + answers[:2].tobytes()).hexdigest(),
            )
            yield key, torch.from_numpy(prompts[:2].astype("int64")), torch.from_numpy(
                answers[0].astype("int64")
            )


def grade(result, target):
    """Compute only first-token loss. Keep generated IDs and pair addresses private."""
    require(tuple(result) == ARMS and target.shape == (4,), "Missing interventions or labels")
    graded = {}
    for arm, (pair, prediction, logits) in result.items():
        nll = F.cross_entropy(logits[None], target[:1]).item()
        require(
            bool(torch.isfinite(logits).all())
            and isfinite(nll)
            and nll >= 0
            and prediction.shape == (4,)
            and int(logits.argmax()) == int(prediction[0]),
            "Invalid logits or continuation",
        )
        graded[arm] = dict(pair=list(pair), ids=prediction.tolist(), nll=nll)
    return graded


def run_case(model, key, prompts, target):
    row = {"key": key}
    for name, prompt in zip(HISTORIES, prompts, strict=True):
        raw = generate(model, prompt, key["target"], key["seed"])
        row[name] = grade(raw, target)
        del raw
    return row


def unpack(row, key, target, vocab):
    """Reconstruct binary outcomes from the private packet and canonical four-token answer."""
    require(
        type(row) is dict and set(row) == {"key", *HISTORIES} and row["key"] == key,
        "Unmatched probe",
    )
    out = dict(language=key["language"])
    gold = target.tolist()
    require(
        len(gold) == 4 and all(type(i) is int and 0 <= i < vocab for i in gold), "Invalid reference"
    )
    for name in HISTORIES:
        scores = out[name] = {}
        require(type(row[name]) is dict and set(row[name]) == set(ARMS), "Missing prediction")
        arms = row[name]
        oracle = oracles(tuple(arms["native"]["pair"]), key["target"])
        same = {}
        for arm in ARMS:
            record = arms[arm]
            require(
                type(record) is dict
                and set(record) == {"ids", "pair", "nll"}
                and type(record["pair"]) is list,
                "Unexpected measurement",
            )
            pair = validate(tuple(record["pair"]))
            ids, loss = record["ids"], record["nll"]
            require(
                type(ids) is list
                and len(ids) == 4
                and all(type(i) is int and 0 <= i < vocab for i in ids)
                and type(loss) is float
                and isfinite(loss)
                and loss >= 0
                and (arm in LIVE or oracle[arm] == pair),
                "Bad prediction, loss or privileged pair",
            )
            require(
                same.setdefault(pair, record) == record,
                "Identical ordered pairs produced different predictions",
            )
            scores[arm] = dict(
                nll=loss,
                first=int(ids[0] == gold[0]),
                exact=int(ids == gold),
                hit=int(key["target"] in pair),
            )
    return out
