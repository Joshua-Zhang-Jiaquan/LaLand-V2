"""Paired causal language diagnostic on the fixed 16K development panel."""

import argparse
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from data import PANEL, read, check, save, sha
from evaluate import DOMAINS, panel
from analysis_dev import conditional_cpu
from conditional_reader import receipts
from chain_transfer import audit
from evaluation import development as dev
from . import mix

SIZES = (4096, 16384)
SLOTS = 32
BATCH = 2
SEED = 20261229
DRAWS = 10000


def source():
    return dict(
        native=conditional_cpu.source(), data=PANEL, selector=audit.ARTIFACT,
        observer=sha(Path(__file__)), mixture=sha(Path(mix.__file__)), beta=mix.BETA,
        stage="posthoc-16k-language", split="development", device="CPU", batch=BATCH,
        slots=mix.ACTIVE, draws=DRAWS, seed=SEED, sign="augmented minus native",
    )


@torch.inference_mode()
def causal(m, seq, lexical):
    """Reproduce score_suffix through the last active slot, preserving native routes."""
    check(not m.training and m.cfg.decoder == "diffusion" and seq.ndim == 2, "decoder")
    offset = seq.shape[1] - 256
    past = m.commit(seq[:, :offset])
    x = seq[:, offset:].reshape(len(seq), 8, SLOTS)
    rot = m.rotation(x, offset)
    plan, bank, selected, _, _ = m.prepare(x, rot, False, False, past)
    check(torch.equal(selected, torch.tensor(lexical, dtype=torch.long)), "native read changed")
    t = x.new_full(x.shape[:2], 4)
    losses = []
    for k in range(mix.ACTIVE):
        observed = x.clone()
        observed[:, :, k:] = m.cfg.mask_id
        h, _, _ = m.denoise(observed, t, rot, plan, bank)
        logits = dev.slot_logits(m, h, bank, k).flatten(0, 1)
        loss = F.cross_entropy(logits, x[:, :, k].flatten(), reduction="none")
        losses.append(loss)
    return torch.stack(losses, -1).double()


def contributions(mass, gold, nll, top):
    check(gold.shape == top.shape == nll.shape, "misalignment")
    total = mass.total()
    matched = mass.matched(gold)
    change = mass.nll_delta(gold, nll)
    missing = matched == 0
    penalty = -torch.log1p(-mix.BETA * total)
    check(torch.isfinite(change).all() and torch.allclose(change[missing], penalty[missing]),
          "invalid language difference")
    return dict(delta=change, miss_penalty=penalty * missing,
                supported_delta=change * ~missing, touched=total > 0,
                address_supported=~missing, wrong_top=(top != gold) & (top >= 0),
                correct_top=top == gold, mass=total, gold_mass=matched, native_active=nll)


def score(m, reader, docs, cap):
    rows = docs[:, -cap:]
    pairs, lexical = zip(*(mix.language_pairs(doc) for doc in rows), strict=True)
    # All choices precede target extraction. Each prefix stops before its own block.
    prepared = [pair for row in pairs for pair in row]
    mass, top, use = reader.address(prepared)
    seq = torch.tensor(rows.astype("int64"))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        nll = causal(m, seq, lexical)
    gold = seq[:, -256:].reshape(-1, 32)[:, :mix.ACTIVE]
    values = contributions(mass, gold, nll, top)
    return [
        dict(fingerprint=dev._digest(doc), suffix=dev._digest(doc[-256:]),
             use_both=int(use.reshape(-1, 8)[j].sum()),
             **{k: v.reshape(len(rows), -1)[j].sum().item() for k, v in values.items()})
        for j, doc in enumerate(rows)
    ]


def interval(d, ids):
    draws = d[np.arange(len(d))[:, None, None], ids].mean(axis=(0, 2))
    return dict(mean=float(d.mean()), interval95=np.quantile(draws, [.025, .975]).tolist())


def summarize(rows):
    check(set(rows) == set(map(str, SIZES)), "context inventory")
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0, 64, size=(4, DRAWS, 64))
    output, matrices = {}, []
    for cap in SIZES:
        part = rows[str(cap)]
        check(len(part) == 256, "document inventory")
        d = np.array([r["delta"] for r in part], dtype=float).reshape(4, 64) / 256.
        check(np.isfinite(d).all(), "nonfinite NLL delta")
        table = {}
        for i, domain in enumerate(DOMAINS):
            data = part[i * 64:(i + 1) * 64]
            sums = {k: sum(r[k] for r in data) for k in data[0] if k not in ("fingerprint", "suffix")}
            check(abs(sums["delta"] - sums["miss_penalty"] - sums["supported_delta"]) < 1e-6,
                  "decomposition")
            table[domain] = dict(
                nll_change=interval(d[i:i+1], ids[i:i+1]), tokens=16384, blocks=512,
                no_support_penalty=sums["miss_penalty"] / 16384,
                supported_change=sums["supported_delta"] / 16384,
                mean_mass=sums["mass"] / 16384,
                native_active_nll=sums["native_active"] / (512 * mix.ACTIVE),
                **{k: sums[k] for k in ("use_both", "touched", "address_supported",
                                        "wrong_top", "correct_top")},
            )
        matrices.append(d)
        output[str(cap)] = dict(domains=table, equal_domain=interval(d, ids), tokens=65536)
    output["additional_change_16k_minus_4k"] = interval(matrices[1] - matrices[0], ids)
    return output


def verify(out, root, digest):
    check(sha(out / "complete.json") == digest, "receipt changed")
    expected = read(out / "complete.json")
    check(expected["source"] == source() and expected["hashes"] == {
        f: sha(out / f) for f in ("private.json", "aggregate.json")}, "private run changed")
    rows = read(out / "private.json")
    docs = panel(root)[:, :, :16384].reshape(256, 16384)
    for n in SIZES:
        for record, x in zip(rows[str(n)], docs, strict=True):
            check(record["fingerprint"] == dev._digest(x[-n:]) and
                  record["suffix"] == dev._digest(x[-256:]), "wrong document or pairing")
    aggregate = dict(source=source(), results=summarize(rows))
    check(read(out / "aggregate.json") == aggregate, "wrong aggregate")
    return aggregate


def run(root, out, selector, checkpoint):
    check(torch.get_num_threads() == 1, "use a single CPU thread")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    code = source()
    reader = mix.Frozen(selector)
    model = conditional_cpu.load_cpu(checkpoint, root)
    check(receipts.EXPECTED["sha256"] == code["native"]["checkpoint"], "changed base")
    print("verified reader and native model", flush=True)
    corpus = panel(root)
    rows = {str(n): [] for n in SIZES}
    with torch.inference_mode():
        for d, name in enumerate(DOMAINS):
            for j in range(0, 64, BATCH):
                docs = corpus[d, j:j+BATCH, :16384]
                for n in SIZES:
                    rows[str(n)].extend(score(model, reader, docs, n))
                if (j + BATCH) % 8 == 0 or j == 0:
                    print("scored", name, j + BATCH, flush=True)
                    save(out / "private.json", rows)
    check(source() == code, "changed evaluator")
    save(out / "aggregate.json", dict(source=code, results=summarize(rows)))
    save(out / "complete.json", dict(source=code, hashes={
        f: sha(out / f) for f in ("private.json", "aggregate.json")}))
    digest = sha(out / "complete.json")
    verify(out, root, digest)
    print("complete", digest, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--selector", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--verify")
    args = cli.parse_args()
    if args.verify:
        verify(args.out, args.data, args.verify)
        print("verified")
    else:
        run(args.data, args.out, args.selector, args.checkpoint)
