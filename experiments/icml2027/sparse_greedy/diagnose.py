"""Independent normalized FP64 greedy reference over the full joint distribution."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from donor_65.members import require, sha, read
from pointer_posterior import qualify
from . import from_terms, audit


def literal(raw, ids, valid, attention, keep, copy):
    # Use independent dense FP64 scatter, without the candidate's sort or reductions.
    values = raw.double().softmax(-1)
    mass = torch.stack((keep, copy), dim=1).double().softmax(-1)
    support = attention.double().masked_fill(~valid, -torch.inf)
    exists = valid.any(dim=1)
    require((mass[~exists, 1] == 0).all(), "pointer mass without support")
    weight = torch.where(exists[:, None], support, torch.zeros_like(support)).softmax(
        -1
    )
    joint = (values * mass[:, 0:1]).scatter_add_(1, ids, mass[:, 1:] * weight)
    deviation = (joint.sum(1) - 1).abs().max().item()
    require(deviation < 1e-11, "reference normalization")
    best, winner = joint.max(-1)
    vocab = values.gather(1, winner[:, None]).squeeze(1).log()
    return winner, best.log(), vocab, deviation


def measure(net, x):
    labels = x[:, -256:].reshape(1, 8, 32)
    prefix = net.commit(x[:, :-256])
    rot = net.rotation(labels, x.shape[1] - 256)
    plan, bank, *_ = net.prepare(labels, rot, False, False, prefix)
    h, _, _ = net.denoise(labels, labels.new_ones(labels.shape[:2]), rot, plan, bank)
    assignment = bank[5]
    head = net.copy_head
    terms = head.terms(h, assignment)
    slots = torch.arange(256).reshape_as(labels)
    rows = []
    for tile in range(4):
        sel = (slots // 64) == tile
        raw = net.logits(h[sel])
        dense = head.combine(raw, h, assignment, sel)
        original = dense.max(dim=-1)
        alt = [
            from_terms(raw, assignment, terms, sel, tile=size) for size in (8192, 4096)
        ]
        ids = assignment.ids.unsqueeze(2).expand_as(terms.pointer)[sel]
        valid = assignment.valid.unsqueeze(2).expand_as(terms.pointer)[sel]
        second = dense.topk(2, dim=-1).values
        near = (second[:, 0] - second[:, 1]) <= 4e-5
        del dense
        # Compare both versions with the original vocabulary arithmetic at the exact reference winner.
        base = raw.float().log_softmax(-1)
        for i in range(0, 64, 4):
            idx = slice(i, i + 4)
            winner, logp, vocab, dev = literal(
                raw[idx],
                ids[idx],
                valid[idx],
                terms.pointer[sel][idx],
                terms.log_keep[sel][idx],
                terms.log_copy[sel][idx],
            )
            err = base[idx].gather(1, winner[:, None]).squeeze(1).double() - vocab
            require(torch.isfinite(err).all(), "nonfinite reference")
            metrics = {}
            for name, decided, score in (
                ("original", original.indices[idx], original.values[idx]),
                ("tile8192", alt[0].ids[idx], alt[0].log_prob[idx]),
                ("tile4096", alt[1].ids[idx], alt[1].log_prob[idx]),
            ):
                wrong = decided != winner
                delta = score.double() - logp
                metrics[name] = dict(
                    mismatches=int(wrong.sum()),
                    mismatches_near_tie=int((wrong & near[idx]).sum()),
                    over_threshold=int((delta.abs() >= 2e-5).sum()),
                    max_abs=float(delta.abs().max()),
                )
            rows.append(
                dict(
                    paths=metrics,
                    near_tie=int(near[idx].sum()),
                    mass_error=dev,
                    original_base_error=float(err.abs().max()),
                    matched_parity=max(
                        float((entry.log_prob[idx] - original.values[idx]).abs().max())
                        for entry in alt
                    ),
                )
            )
        del base, raw
    return rows


def run(root, pilot, arm):
    require(
        arm in qualify.ARMS and torch.get_num_threads() == 1,
        "unexpected reader or CPU threads",
    )
    file = audit.HERE / "evidence" / (arm.lower() + "-8834.json")
    prior = sha(file)
    require(
        prior
        == {
            "F1": "2ded25eae890893b3ff31a715c3b1796c5f8946fb3ca44aff05314161838d4ba",
            "F2": "c63275ce44e22afbad76078fadd0d901f52b2014d6a4411c426b226df9f32014",
        }[arm],
        "wrong comparison",
    )
    baseline = read(file, prior)
    inputs, pin = qualify.sources(pilot)
    require(
        baseline["training"] == pin
        and baseline["reader"] == qualify.binding(arm)["identity"]
        and baseline["eligible"] is False
        and baseline["implementation"]
        == {k: sha(audit.HERE / k) for k in ("audit.py", "__init__.py", "DESIGN.md")},
        "baseline drift",
    )
    net, _ = qualify.models(root, arm)
    rows = []
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for x in inputs:
            rows.extend(measure(net, torch.from_numpy(x.astype(np.int64))[None]))
    top = lambda key: max(r[key] for r in rows)
    require(
        4 * len(rows) == baseline["tokens"] == 768
        and top("matched_parity") == baseline["max_error"]
        and sum(r["near_tie"] for r in rows) == baseline["near_tie"],
        "cannot reproduce baseline",
    )
    paths = {
        k: {
            m: (max if m == "max_abs" else sum)(r["paths"][k][m] for r in rows)
            for m in record
        }
        for k, record in rows[0]["paths"].items()
    }
    return dict(
        prior=prior,
        arm=arm,
        split="train",
        eligible=False,
        positions=baseline["tokens"],
        paths=paths,
        original_base_max_abs=top("original_base_error"),
        mass_max_error=top("mass_error"),
        matched_parity=top("matched_parity"),
        implementation=sha(Path(__file__)),
        design=sha(audit.HERE / "DIAGNOSIS.md"),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--arm", choices=qualify.ARMS, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
