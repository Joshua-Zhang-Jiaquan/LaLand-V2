"""Generated stress tests only. No private samples, checkpoint or scheduler inputs."""

import json
import math

import torch
from torch.nn import functional as F

from cycle_two.model import Address

from .model import Model, preset


def distinct(n, alphabet, rng):
    return torch.rand(n, alphabet, generator=rng).argsort(-1)


@torch.no_grad()
def direct(n=240, ambiguous=False):
    """Compare the same random tiny decoder with and without the alignment channels."""
    torch.manual_seed(115)
    rng = torch.Generator().manual_seed(207)
    model = Model(preset("F2", "tiny")).eval()
    counts = {
        key: dict(first=0, complete=0, matched_nll=0.0, unrelated_nll=0.0)
        for key in ("disabled", "enabled", "full_trust")
    }
    for start in range(0, n, 8):
        b = min(n - start, 8)
        tokens = distinct(b, 96, rng)
        first = torch.arange(start, start + b) % 30
        width = torch.randint(2, 12, (b,), generator=rng)
        source = torch.randint(2, (b,), generator=rng)
        target = []
        decoy = []
        for i in range(b):
            k = int(width[i])
            j = int(source[i]) * 16 + int(torch.randint(k, 14, (), generator=rng))
            t = 64 + int(first[i])
            tokens[i, t - k : t] = tokens[i, j - k : j]
            if ambiguous:
                # The competing page has the very same matched history at the
                # same offset and a different continuation. Rank is randomized.
                other = (j + 16) % 32
                tokens[i, other - k : other] = tokens[i, j - k : j]
            target.append(tokens[i, j : j + 3])
            decoy.append(tokens[i, t])
        target = torch.stack(target)
        decoy = torch.stack(decoy)
        state = model.commit(tokens[:, :64])
        y = tokens[:, 64:].unsqueeze(1)
        y = y.masked_fill(
            torch.arange(32)[None, None, :] >= first[:, None, None], model.cfg.mask_id
        )
        rot = model.rotation(y, 64)
        # Isolate reading given access to the same pages. Never force a slot.
        pair = torch.tensor([[[0, 1]]]).expand(b, 1, 2)
        plan, bank, *_ = model.prepare(
            y, rot, False, False, state, diagnostics={"force": pair}, read_only=True
        )
        for name, record in counts.items():
            model.copy_head.reliability.bias.fill_(20.0 if name == "full_trust" else 0.0)
            generated = y.clone()
            for i in range(3):
                h = model.denoise(generated, None, rot, plan, bank)[0]
                if name == "disabled":
                    h = h[..., : model.cfg.d_model]
                sel = (torch.arange(b), 0, first + i)
                scores = model.score_slots(h, bank, sel)
                generated[sel] = scores.argmax(-1)
                if not i:
                    record["matched_nll"] += (
                        float(F.cross_entropy(scores, target[:, 0], reduction="sum")) / n
                    )
                    record["unrelated_nll"] += (
                        float(F.cross_entropy(scores, decoy, reduction="sum")) / n
                    )
            actual = generated[:, 0].gather(1, first[:, None] + torch.arange(3))
            record["first"] += int((actual[:, 0] == target[:, 0]).sum())
            record["complete"] += int((actual == target).all(-1).sum())
    return dict(rows=n, **counts)


def lag_batch(rng, shift, n, held):
    """Move the shared sequence away from the prediction boundary by a random gap."""
    rows = distinct(n, 96, rng)
    source = rows[:, :32]
    visible = rows[:, 32:80]
    slots = torch.randint(16, (n,), generator=rng) * 2 + int(held)
    targets = []
    for i in range(n):
        # Train on even source end positions and destination slots. Test odd ones.
        stop = int(torch.randint(2, 6, (), generator=rng)) * 2 + int(held)
        j = 16 * int(torch.randint(2, (), generator=rng)) + stop
        t = 16 + int(slots[i]) - int(torch.randint(1, 8, (), generator=rng))
        width = int(torch.randint(3, min(stop + 2, 9), (), generator=rng))
        visible[i, t - width : t] = source[i, j + 1 - width : j + 1]
        targets.append(source[i, j + shift])
    return source, visible, slots, torch.stack(targets)


def displacement(shift):
    """Isolate learnability of a signed offset without injecting it into the decoder."""
    torch.manual_seed(222)
    rng = torch.Generator().manual_seed(117)
    net = Model(preset("F2", "tiny"))
    net.requires_grad_(False)
    head = net.copy_head
    trainable = [head.shift.bias, head.reliability.bias]
    for p in trainable:
        p.requires_grad_(True)
    opt = torch.optim.Adam(trainable, lr=0.08)

    def loss(n, held):
        ids, visible, t, targets = lag_batch(rng, shift, n, held)
        # Deliberately neutral decoder, evidence scores and address keys. A
        # shared pair of biases is fitted only by pooled next-token likelihood.
        h = torch.zeros(n, 1, 32, 32)
        read = Address(
            ids[:, None],
            torch.zeros(n, 1, 32, 64),
            torch.ones(n, 1, 32, dtype=torch.bool),
            torch.zeros_like(h),
        )
        p = head.adjustment(h, visible[:, None, :16], visible[:, None, 16:], read)
        logits = head.combine(
            torch.zeros(n, 96), torch.cat((h, p), -1), read, (torch.arange(n), 0, t)
        )
        return F.nll_loss(logits, targets), int((logits.argmax(-1) == targets).sum())

    test = rng.get_state()
    with torch.no_grad():
        before, initial = loss(128, True)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        score, _ = loss(16, False)
        score.backward()
        opt.step()
    rng.set_state(test)
    with torch.no_grad():
        after, final = loss(128, True)
    assert math.isfinite(after.item())
    return dict(
        rows=128,
        initial=initial,
        final=final,
        before=before.item(),
        after=after.item(),
        learned_offset=int(head.shift.bias[:-2].argmax()) - 15,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = dict(
        direct=direct(),
        ambiguous=direct(ambiguous=True),
        offsets={s: displacement(s) for s in (-3, 3)},
    )
    print(json.dumps(results, indent=2))
