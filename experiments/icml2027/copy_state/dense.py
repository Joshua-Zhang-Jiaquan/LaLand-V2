"""Recompute dense probabilities and mutate unseen tokens on three fixed training rows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import sha
from remote_cues.intervention import prepare

from . import __main__ as stored
from . import check, literal, Record, training
from .controls import ALL, predict


def addresses(x, pages, read):
    start = x.size(-1) - 256
    limit = torch.arange(start, x.size(-1), 32)[None, :, None] // 16 - 1
    check(
        pages.shape == (1, 8, 2)
        and pages.dtype == torch.long
        and ((pages >= 0) & (pages < limit)).all()
        and (pages[..., 0] != pages[..., 1]).all(),
        "pair must precede the recent page and be distinct",
    )
    windows = x[0].reshape(-1, 16)
    check(
        read.valid.all() and torch.equal(windows[pages].flatten(-2), read.ids),
        "wrong retrieved tokens",
    )


def blocks(model, x, prefix=None):
    prefix, pages, bank, h = prepare(model, x, 256, prefix=prefix)
    read = bank[5]
    addresses(x, pages, read)
    terms = model.copy_head.terms(h, read)
    return prefix, pages, bank, h, terms


def one(model, x, pack, fits, j):
    _, _, bank, h, terms = pack
    read = bank[5]
    select = torch.zeros(1, 8, 32, dtype=torch.bool)
    select[0, j] = True
    logits = model.logits(h[select])
    target = x[0, -256:].view(8, 32)[j]
    mixture = model.copy_head.combine(logits, h, read, select)
    deployed = -mixture.float().log_softmax(dim=1).gather(1, target[:, None])[:, 0]
    del mixture
    scores, probes, mass = literal.literal_block(
        logits,
        terms.pointer[0, j],
        read.ids[0, j].expand(32, -1),
        torch.stack([terms.log_keep[0, j], terms.log_copy[0, j]], dim=-1),
        target,
        fits,
        evidence=(32 if j == 0 else 0),
    )
    return (
        scores,
        probes,
        mass,
        float((torch.tensor(scores["A"], dtype=torch.float64) - deployed).abs().max()),
    )


@torch.inference_mode()
def verify(model, x, record, fits):
    pack = blocks(model, x)
    rows = [one(model, x, pack, fits, j) for j in range(8)]
    measured = {key: np.asarray([row[0][key] for row in rows]) for key in ALL}
    sparse = predict(record, fits)
    errors = {key: float(np.max(np.abs(measured[key] - sparse[key]))) for key in ALL}
    for name in ("C", "A"):
        a = measured[name] - measured["D"]
        b = sparse[name] - sparse["D"]
        errors[name + "_minus_D"] = float(np.max(np.abs(a - b)))
    check(max(errors.values()) < 1e-8, "dense calculation mismatch " + str(errors))
    check(max(row[3] for row in rows) <= 0.0002, "changed deployed head")
    for cut in (0, 11):
        alt = x.clone()
        alt[:, cut - 256 :] = (alt[:, cut - 256 :] + 1) % model.cfg.text_vocab
        modified = blocks(model, alt, prefix=pack[0])
        check(
            torch.equal(pack[1][:, 0], modified[1][:, 0])
            and torch.equal(pack[3][0, 0, : cut + 1], modified[3][0, 0, : cut + 1])
            and all(
                torch.equal(a[0, 0, : cut + 1], b[0, 0, : cut + 1])
                for a, b in zip(pack[-1], modified[-1], strict=True)
            ),
            "future tokens changed the prefix",
        )
        _, probe, _, _ = one(model, alt, modified, fits, 0)
        check(
            probe[: cut + 1] == rows[0][1][: cut + 1],
            "pre-token distribution or shift changed",
        )
    return dict(
        width=x.size(1),
        scored=256,
        max_absolute_nats=errors,
        deployed_max_absolute_nats=max(row[3] for row in rows),
        max_normalization_error=max(row[2] for row in rows),
        cuts_passed=[0, 11],
    )


def run(root, pilot, private, receipt, report, expected):
    check(sha(report) == expected, "aggregate changed")
    original = json.loads(report.read_bytes())
    header, chain, rows = stored.collect(pilot, root, private, receipt, True)
    fits = stored.analyze(*stored.group(rows))
    check(
        original
        == dict(
            binding=header,
            receipt=chain,
            records=len(rows),
            results=fits,
            max_deployed_absolute_error=max(d for _, d in rows),
        ),
        "cohort or fit drift",
    )
    samples, key = training.sample(pilot)
    check(key == stored.DATA, "training samples changed")
    model = stored.reader(root)
    results = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for ordinal in (0, 256, 384):
            packet, index, width = stored.CASES[ordinal]
            check(index == 0, "not first locked row")
            tokens = samples[packet][index : index + 1, -width:].astype(np.int64)
            result = verify(
                model, torch.from_numpy(tokens), Record(*rows[ordinal][0]), fits["fits"]
            )
            results.append(dict(cohort=("screen", "early")[packet], **result))
    tests = [
        Path(__file__),
        Path(literal.__file__),
        Path(__file__).with_name("VERIFICATION.md"),
    ]
    return dict(
        sample_split="training",
        receipt=chain,
        aggregate=expected,
        source=hashlib.sha256("".join(sha(p) for p in tests).encode()).hexdigest(),
        precision="CPU BF16 forward, deployed FP32, independent FP64 mixtures",
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        audit=results,
        eligible_development=bool(fits["eligible_development"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "private", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("receipt", "expected"):
        parser.add_argument("--" + name, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
