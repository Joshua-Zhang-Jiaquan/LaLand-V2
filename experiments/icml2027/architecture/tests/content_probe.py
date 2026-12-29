"""Synthetic CPU-only source shift, rank and counterfactual key challenge.

The test model is local to this file. Its inputs are standard clean 32-token
blocks, without answer positions, labels, evidence or task metadata.
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import architecture
from architecture import routing
from architecture.copy_read import CopyHead, CopyRead, Terms
from architecture.tests.distinct_probe import streams, summary

SEEN = (0, 2, 4)
UNSEEN = (1, 3)


def fixture(seed, offsets, case="ordinary", batch=8):
    """Generate an alternate binding and choose one random offset per potential source."""
    ids, mask, evidence = streams(seed, batch)
    ids = ids.view(batch, -1, 32)
    g = torch.Generator().manual_seed(seed + 3000000)
    row = torch.arange(batch)
    p = evidence[:, -1, 0] // 2
    # Reserve a second historical binding which no earlier query used.
    occupied = torch.zeros(batch, 13, dtype=torch.bool)
    occupied[:, 6::3] = True
    occupied.scatter_(1, evidence[:, 6::3, 0] // 2, True)
    other = torch.rand(batch, 13, generator=g).masked_fill(occupied, -1).argmax(1)
    pair = torch.stack((p, other), 1) * 2
    if case == "near":
        key = ids[row, p, :8]
        value = ids[row, p, 8:12]
        # Two different values and two keys differing at one random position.
        changes = torch.randint(8, (batch,), generator=g)
        extra = torch.rand(batch, 48, generator=g).scatter_(1, key, -1).argmax(-1)
        alt = key.clone()
        alt[row, changes] = extra
        different = (
            48
            + torch.rand(batch, 16, generator=g)
            .scatter_(1, value - 48, -1)
            .argsort(1, descending=True)[:, :4]
        )
        ids[row, other, :8] = alt
        ids[row, other, 8:12] = different
    elif case == "shared_vocab":
        ids = torch.where(ids >= 48, ids - 48, ids)
    elif case != "ordinary":
        raise ValueError("unrecognized synthetic fixture")
    alternate = ids[row, other, :12].clone()
    # Every possible binding, including distractors, moves. The second page
    # of each block and earlier answer blocks are unchanged.
    shifts = torch.tensor(offsets)[torch.randint(len(offsets), ids.shape[:2], generator=g)]
    shifts[:, 6::3] = 0
    idx = (torch.arange(16) - shifts[..., None]) % 16
    ids[:, :, :16] = ids[:, :, :16].gather(2, idx)
    return ids.flatten(1), mask, pair, alternate


class ContentHead(CopyHead):
    """Learn relative source lag from each visible token, identically on both pages."""

    def __init__(self, c):
        super().__init__(c)
        del self.q, self.k, self.source, self.slot, self.relative
        # Same 8192 parameters as the tiny original address head.
        self.kernel = nn.Parameter(torch.zeros(32, 16, 16))

    def prepare(self, archive, chosen, values, valid, shuffle):
        x = (
            chosen.new_zeros((*chosen.shape, 16))
            if archive is None
            else archive.fetch(chosen).long()
        )
        if shuffle:
            x = x.roll(7, -1)
        return CopyRead(x.flatten(2), None, valid[:, :, 16:])

    def condition(self, visible, read):
        b, s, t = visible.shape
        # No cross-page convolution. A source token can use preceding tokens on
        # that page and the entire immediately preceding clean page of the query.
        src = read.ids.reshape(b, s, 2, 16)
        match = visible[:, :, None, :, None] == src.unsqueeze(3)
        match = match & read.valid.reshape(b, s, 2, 1, 16)
        alignment = F.conv1d(match.reshape(-1, t, 16).float(), self.kernel, padding=15)[..., :16]
        raw = alignment.view(b, s, 2, 32, 16).transpose(2, 3).flatten(3)
        return read._replace(keys=raw)

    def terms(self, h, read):
        gate = self.gate(h).float().squeeze(-1) + self.gate_slot.float()
        support = read.valid.unsqueeze(2)
        pointer = F.log_softmax(read.keys.float().masked_fill(~support, -1e30), -1)
        available = read.valid.any(-1, keepdim=True)
        return Terms(
            pointer,
            torch.where(available, F.logsigmoid(-gate), 0.0),
            torch.where(available, F.logsigmoid(gate), -torch.inf),
        )


class ContentModel(architecture.Model):
    def __init__(self, c):
        super().__init__(c)
        self.copy_head = ContentHead(c)

    def prepare(
        self,
        blocks,
        rot,
        ck=False,
        training_labels=True,
        past=None,
        commit_only=False,
        diagnostics=None,
        keep_encoder=0,
        **kwargs,
    ):
        output = super().prepare(
            blocks, rot, ck, training_labels, past, commit_only, diagnostics, keep_encoder, **kwargs
        )
        if commit_only or len(output[1]) != 6:
            return output
        plan, bank, chosen, aux, state = output
        # No current or future block is visible. Prediction uses the archived
        # final complete page. Packed rows shift every query by a full block.
        visible = (
            blocks.new_full((len(blocks), 1, 16), -1)
            if past is None
            else past.copy_ids.chunks[-1][:, -1:].long()
        )
        visible = torch.cat((visible, blocks[:, :-1, 16:]), 1)
        read = self.copy_head.condition(visible, bank[5])
        return plan, (*bank[:5], read), chosen, aux, state


def randomized_order(generator):
    select = routing.select

    def mixed(*args):
        chosen, ids = select(*args)
        flip = torch.rand((*chosen.shape[:-1], 1), generator=generator) < 0.5
        return torch.where(flip, chosen.flip(-1), chosen), ids

    return patch.object(routing, "select", mixed)


def model(variant):
    c = architecture.preset("tiny", retrieval="lexical", supervision="none", copy_dim=64)
    if variant == "content":
        return ContentModel(c)
    if variant in ("original", "random_rank"):
        return architecture.build_model(c)
    raise ValueError("unsupported synthetic model")


def measures(records):
    scores = torch.cat(records)
    return dict(
        zip(
            ("first_accuracy", "token_accuracy", "exact", "first_nll"),
            scores.mean(0).tolist(),
            strict=True,
        )
    )


@torch.inference_mode()
def evaluate(net, case, offsets, rows=128, data_seed=0):
    net.eval()
    outputs = {}
    route = []
    pairs = []
    changed = []
    for i in range(0, rows, 8):
        seed = 900000 + data_seed + i
        ids, _, pair, alternative = fixture(seed, offsets, case)
        seeds = list(range(seed, seed + 8))
        prefix = ids[:, :-32]
        label = ids[:, -32:-28]
        state = net.commit(prefix)

        def score(name, s, target, **diagnostics):
            first, y, pages, _ = net.predict(s, seed=seeds, diagnostics=diagnostics)
            outcomes = summary(first, y, target)
            outputs.setdefault(name, []).append(outcomes)
            return outcomes[:, 2].bool(), pages

        live, pages = score("live", state, label)
        hit = pages == pair[:, :1]
        route.append(torch.cat((hit, hit & live[:, None]), 1))
        score("reversed_live", state, label, force=pages.flip(-1).unsqueeze(1))
        score("no_copy", state, label, no_copy=True)
        # Controlled two-page intervention. Change only the last visible key.
        alt = prefix.clone()
        alt[:, -8:] = alternative[:, :8]
        alternate = net.commit(alt)
        alt_label = alternative[:, 8:12]
        other, hits = score("alternate_live", alternate, alt_label)
        changed.append(torch.stack((other, (hits[:, 0] == pair[:, 1])), 1))
        fixed = []
        for name, forced in (("ab", pair), ("ba", pair.flip(-1))):
            left, _ = score(name + "_a", state, label, force=forced[:, None])
            right, _ = score(name + "_b", alternate, alt_label, force=forced[:, None])
            fixed.extend([left, right])
        pairs.append(torch.stack(fixed, 1))
    net.train()
    summary_counts = {name: measures(observed) for name, observed in outputs.items()}
    rates = torch.cat(route).float().mean(0).tolist()
    selected = dict(
        zip(("hit_first", "hit_second", "exact_first", "exact_second"), rates, strict=True)
    )
    ab, ba = torch.cat(pairs).chunk(2, 1)
    selected["other_key_hit_first"] = float(torch.cat(changed)[:, 1].float().mean())
    selected["both_keys_at_ab"] = float(ab.all(-1).float().mean())
    selected["both_keys_at_ba"] = float(ba.all(-1).float().mean())
    selected["both_keys_both_orders"] = float((ab & ba).all(-1).float().mean())
    return {"selected": selected, "conditions": summary_counts}


@torch.inference_mode()
def shifted_prompts(net, data_seed, rows=128):
    """Stress the visible query boundary. The binding and page IDs stay fixed."""
    net.eval()
    out = {}
    for gap in range(5):
        trials = []
        for i in range(0, rows, 8):
            seed = 900000 + data_seed + i
            ids, _, pair, _ = fixture(seed, UNSEEN)
            x = ids[:, :-32].clone()
            x[:, -16:] = x[:, -16:].roll(-gap, -1)
            state = net.commit(x)
            seeds = list(range(seed, seed + 8))
            label = ids[:, -32:-28]
            first, y, pages, _ = net.predict(state, seed=seeds)
            reverse = net.predict(
                state, seed=seeds, diagnostics={"force": pair.flip(-1).unsqueeze(1)}
            )
            primary = net.predict(state, seed=seeds, diagnostics={"force": pair.unsqueeze(1)})
            values = [
                (pages[:, 0] == pair[:, 0]).float(),
                summary(first, y, label)[:, 2],
                summary(*primary[:2], label)[:, 2],
                summary(*reverse[:2], label)[:, 2],
            ]
            trials.append(torch.stack(values, 1))
        out[str(gap)] = dict(
            zip(
                ("hit_first", "live", "controlled_first", "controlled_second"),
                torch.cat(trials).mean(0).tolist(),
                strict=True,
            )
        )
    net.train()
    return out


def run(variant, steps, seed=740, replica=False, kernel_output=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = model(variant)
    data_seed = 10000 if replica else 0
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed + 101)
    records = []
    start = time.process_time()
    with randomized_order(gen) if variant == "random_rank" else nullcontext():
        for step in range(1, steps + 1):
            ids, answers, _, _ = fixture(100000 + data_seed + step, SEEN)
            opt.zero_grad(set_to_none=True)
            data = architecture.corruption(ids, answers, 200000 + data_seed + step)
            cost, route, _, _ = net(ids, *data, ck=False, policy=(0, 128, 0))
            loss = cost.sum() / answers.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if step in {1, 50, 100, 200, 300, steps}:
                records.append(dict(step=step, train_answer_nll=float(loss.detach())))
                print(variant, round(time.process_time() - start, 1), records[-1], flush=True)
    result = dict(
        variant=variant,
        steps=steps,
        seed=seed,
        train_offsets=SEEN,
        novel_offsets=UNSEEN,
        parameters=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        positions=steps * 8 * 512,
        torch=str(torch.__version__),
        training=records,
        evaluation={},
        rows=128,
    )
    for name, case, offsets in [
        ("ordinary", "ordinary", SEEN),
        ("unseen", "ordinary", UNSEEN),
        ("shared_vocab", "shared_vocab", UNSEEN),
        ("near", "near", UNSEEN),
    ]:
        observed = evaluate(net, case, offsets, data_seed=data_seed)
        result["evaluation"][name] = observed
        print(
            variant,
            name,
            observed["selected"],
            {k: v["exact"] for k, v in observed["conditions"].items()},
            flush=True,
        )
    if replica:
        result["corpus_seed_offset"] = data_seed
        result["query_gaps"] = shifted_prompts(net, data_seed)
        print("independent replica", result["query_gaps"], flush=True)
    if kernel_output is not None:
        weights = net.copy_head.kernel.detach().float().contiguous()
        if not weights.isfinite().all() or list(weights.shape) != [32, 16, 16]:
            raise ArithmeticError("invalid synthetic kernel")
        portable = {
            "format": "laland-synthetic-overlap-v1",
            "shape": list(weights.shape),
            "model_seed": seed,
            "corpus_seed_offset": data_seed,
            "steps": steps,
            "values": weights.tolist(),
        }
        with kernel_output.open("x") as f:
            f.write(
                json.dumps(portable, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("original", "random_rank", "content"), required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=740)
    p.add_argument("--replica", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kernel-output", type=Path)
    args = p.parse_args()
    if args.kernel_output is not None and (
        args.variant != "content"
        or args.kernel_output.exists()
        or args.kernel_output.resolve() == args.out.resolve()
    ):
        raise ValueError("a distinct new kernel destination is allowed only for content")
    if not 1 <= args.steps <= 400 or args.out.exists():
        raise ValueError("choose 1 to 400 updates and a fresh output path")
    args.out.write_text(
        json.dumps(
            run(args.variant, args.steps, args.seed, args.replica, args.kernel_output),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
