"""Small single-threaded CPU intervention on generated token IDs."""
import argparse
from hashlib import sha256
import json
import math
import sys

import torch
from torch.nn import functional as F

from state_loop.model import make
from .design import ARMS, FAMILIES, LABELS, LENGTHS, PAGES, ROOT, UPDATES, inventory, modes, quartet

EXPECTED = "4a592027b12fae72442f73ba41776cc41f10a64aea326925b099619145e1b72b"


def need(value, message):
    if not value:
        raise ValueError(message)


def signature(model):
    h = sha256()
    for name, x in sorted(model.state_dict().items()):
        h.update(f"{name}/{x.dtype}/{tuple(x.shape)}\n".encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def model_for(arm):
    torch.manual_seed(ROOT)
    model = make(arm, "tiny").to(device="cpu", dtype=torch.float32)
    cfg = model.cfg
    need(cfg.text_vocab > max(LABELS) and cfg.local_window == 256
         and cfg.block_size == 32 and cfg.page_size == 16, "reader geometry")
    return model


def predict(model, q, mode, *, future=False, order=None, expected=PAGES):
    """Compute logits without accepting target labels. Restore canonical row order."""
    order = q.order if order is None else order
    need(sorted(order) == list(range(4)), "quartet order")
    ids = torch.tensor([list(q.rows[i]) for i in order], dtype=torch.long, device="cpu")
    blocks = ids.view(4, -1, 32)
    if future:
        blocks[:, -1] = torch.arange(32) + 1
    rot = model.rotation(blocks)
    diag = {"no_copy": True}
    if mode != "intact":
        diag[mode] = True
    plan, bank, chosen, _, _ = model.prepare(
        blocks, rot, training_labels=False, diagnostics=diag, seeds=q.noise,
    )
    need(len(bank) == 5, "active copy path")
    h = model.denoise(blocks, None, rot, plan, bank)[0]
    logits = model.score_slots(h, bank, (slice(None), -1, 0), copy=False)
    need(logits.shape == (4, model.cfg.text_vocab)
         and torch.isfinite(logits).all().item(), "vocabulary logits")
    restore = torch.tensor(order).argsort()
    pages = chosen[:, -1].index_select(0, restore).sort(-1).values
    need(pages.shape == (4, 2), "expected two page IDs")
    hits = (pages == torch.tensor(expected)).all(-1).tolist()
    return logits.index_select(0, restore), hits


def fit(model, emit):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95),
                            weight_decay=0.01, eps=1e-8, fused=False, foreach=False)
    misses = 0
    losses, norms = [], []
    for i in range(UPDATES):
        opt.zero_grad(set_to_none=True)
        q = quartet(True, i, LENGTHS[0])
        logits, hits = predict(model, q, "intact")
        misses += 4 - sum(hits)
        loss = F.cross_entropy(logits, torch.tensor(LABELS))
        loss.backward()
        n = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        need(all(p.grad is None for p in model.copy_head.parameters()), "copy gradient")
        need(any(p.grad is not None for p in model.refiner.cells.parameters()),
             "no cell gradient")
        opt.step()
        losses.append(loss.item())
        norms.append(n.item())
        if not (i + 1) % 32:
            emit(f"{i + 1}/{UPDATES} updates")
    opt.zero_grad(set_to_none=True)
    need(all(math.isfinite(x) for x in losses + norms), "divergent model")
    return dict(losses=losses, norms=norms, misses=misses)


def max_change(a, b):
    need(a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all(),
         "incomparable logits")
    return (a - b).abs().max().item()


@torch.no_grad()
def evaluate(model, arm, emit):
    model.eval()
    rows = []
    diff = dict(future=0.0, permutation=0.0, no_memory=0.0)
    for length in LENGTHS:
        for i in range(FAMILIES):
            q = quartet(False, i, length)
            for mode in modes(arm):
                z, hits = predict(model, q, mode)
                if mode == "intact" and i == 0:
                    changed, hit_later = predict(model, q, mode, future=True)
                    permuted, hit_perm = predict(model, q, mode, order=q.order[::-1])
                    need(hits == hit_later == hit_perm, "selected addresses depend on controls")
                    diff["future"] = max(diff["future"], max_change(z, changed))
                    diff["permutation"] = max(diff["permutation"], max_change(z, permuted))
                if mode == "no_memory":
                    diff[mode] = max(diff[mode], (z.amax(0) - z.amin(0)).max().item())
                need(max(diff.values()) <= 0.00002, f"control failure {diff}")
                labels = torch.tensor(LABELS)
                rows.append(dict(
                    arm=arm, mode=mode, family=i, length=length, digest=q.digest(),
                    nll=F.cross_entropy(z, labels, reduction="none").tolist(),
                    margin=(z[:, 91] - z[:, 90]).tolist(),
                    greedy=z.argmax(-1).tolist(), hits=hits,
                ))
            if not (i + 1) % 8:
                emit(f"{length} tokens, {i + 1}/{FAMILIES} families")
    return rows, diff


@torch.no_grad()
def binding_check(model, emit):
    """Never assign the unqueried pages to the retrieval success check."""
    from .binding import inventory as transfer_inventory, panel, LAYOUTS

    need(transfer_inventory() == "5c121a4e348c0025d2f1daddb9742a572fa6518de235e2b91522731b551b3c9f", "unregistered transfer panel")
    model.eval()
    records = []
    diff = dict(no_memory=0.0, future=0.0)
    for i in range(LAYOUTS):
        for j, t in enumerate(panel(i)):
            for mode in ("intact", "no_memory"):
                z, hits = predict(model, t.q, mode, expected=t.pages)
                if mode == "no_memory":
                    diff[mode] = max(diff[mode], (z.amax(0) - z.amin(0)).max().item())
                elif i == 0:
                    future, pages = predict(model, t.q, mode, expected=t.pages, future=True)
                    need(pages == hits, "changed transfer addresses")
                    diff["future"] = max(diff["future"], max_change(z, future))
                need(max(diff.values()) <= 0.00002, "binding control")
                records.append(dict(
                    layout=i, query=j, mode=mode, digest=t.q.digest(),
                    nll=F.cross_entropy(z, torch.tensor(LABELS), reduction="none").tolist(),
                    margin=(z[:, 91] - z[:, 90]).tolist(),
                    greedy=z.argmax(-1).tolist(), hits=hits,
                ))
        if (i + 1) % 4 == 0:
            emit(f"{i + 1}/{LAYOUTS} binding layouts")
    return dict(panel=transfer_inventory(), max_error=diff, rows=records)


def run(arm, emit):
    need(arm in ARMS and inventory() == EXPECTED, "unregistered input")
    need(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "CPU only")
    torch.use_deterministic_algorithms(True)
    model = model_for(arm)
    before = signature(model)
    training = fit(model, emit)
    after = signature(model)
    need(after != before, "no state change")
    records, diff = evaluate(model, arm, emit)
    binding = binding_check(model, emit)
    need(signature(model) == after, "evaluation changed fitted model")
    return dict(arm=arm, seed=ROOT, parameters=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__), generated=EXPECTED, before=before, after=after,
                training=training, max_error=diff, records=records, binding=binding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", choices=ARMS, required=True)
    arg = parser.parse_args()
    torch.set_num_threads(1)
    result = run(arg.arm, lambda line: print(arg.arm, line, file=sys.stderr, flush=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
