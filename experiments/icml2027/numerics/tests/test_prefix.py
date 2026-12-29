"""Synthetic suffix changes, detached teachers and independent integer routing."""

import architecture as A
import controls
import pytest
import torch
from architecture.archive import hashes, lookup, projections, query_index


def oracle(rows, q, p, origin, prior):
    seen = set()
    for h in range(4):
        bucket = int(q[h])
        old = [] if prior is None else prior[0, h, bucket].long().tolist()
        new = [origin + j for j, k in enumerate(rows[h]) if int(k) == bucket]
        seen.update(sorted([x for x in old + new if 0 <= x < p - 1], reverse=True)[:16])
    for j in (p - 2, p - 3):
        if len(seen) < 2 and j >= 0:
            seen.add(j)
    return sorted(seen)


def test_integer_index():
    g = torch.Generator().manual_seed(1011)
    for vocab in (1, 3, 4096):
        for origin in (0, 32640):
            n = 128
            rows = torch.randint(vocab, (1, 4, n), generator=g)
            q = torch.randint(vocab, (1, 4, n // 2), generator=g)
            positions = origin + torch.arange(0, n, 2)
            prior = None
            if origin:
                prior = torch.full((1, 4, 4096, 17), -1, dtype=torch.int32)
                prior[:, :, 0, :] = torch.arange(origin - 1, origin - 18, -1, dtype=torch.int32)
            all_ids, expected = lookup(rows, q, positions, origin, prior)
            carry = prior
            cursor = 0
            for length in (2, 4, 60, 12, 16, 34):
                stop = cursor + length
                sl = slice(cursor // 2, stop // 2)
                if cursor:
                    one = query_index(
                        q[:, :, cursor // 2 : cursor // 2 + 1],
                        positions[cursor // 2 : cursor // 2 + 1],
                        carry,
                    )
                    assert torch.equal(one, all_ids[:, cursor // 2 : cursor // 2 + 1])
                ids, carry = lookup(
                    rows[:, :, cursor:stop], q[:, :, sl], positions[sl], origin + cursor, carry
                )
                assert torch.equal(ids, all_ids[:, sl])
                cursor = stop
            assert torch.equal(carry, expected)
            for i, p in enumerate(positions.tolist()):
                expected_ids = oracle(rows[0], q[0, :, i], p, origin, prior)
                observed = all_ids[0, i]
                assert observed[observed >= 0].tolist() == expected_ids
    x = torch.randn(1, 128, 128, generator=g)
    projection = projections(128, 729, "cpu")

    def disagreement(rows):
        return int(
            (
                hashes(rows, projection)
                != torch.cat([hashes(row, projection) for row in rows.split(1, 1)], 2)
            ).sum()
        )

    # Near an exact plane, batch-shaped floating point reductions can change a sign.
    z = x - (x @ projection[:, 0]).view(1, -1, 1) * projection[:, 0]
    print("Random and near-plane sign disagreements", disagreement(x), disagreement(z))
    assert torch.equal(
        hashes(x, projection)[:, :, :40],
        hashes(torch.cat((x[:, :40], x[:, 40:] + 1), 1), projection)[:, :, :40],
    )


@pytest.mark.parametrize("decoder", ["diffusion", "ar"])
@pytest.mark.parametrize("hierarchy", [False, True])
def test_research_prefix_and_teacher(decoder, hierarchy):
    torch.manual_seed(143)
    cfg = A.preset(
        "tiny",
        memory="gated",
        retrieval="indexed",
        decoder=decoder,
        hierarchy=hierarchy,
        refinement="diffusion",
        location="persistent",
        rounds=2,
    )
    m = A.build_model(cfg)
    ids = torch.randint(0, 96, (1, 256))
    other = ids.clone()
    # Change the slot to be predicted, all remaining slots and all later blocks.
    other[:, 147:] = (other[:, 147:] + 5) % 96
    clean = torch.randn(1, 256, 32, requires_grad=True)
    noisy_target = torch.randn_like(clean)

    @torch.no_grad()
    def inspect(x, teacher):
        blocks = x.view(1, -1, 32)
        rot = m.rotation(blocks)
        plan, bank, chosen, aux, state = m.prepare(
            blocks, rot, False, True, seeds=[83], teacher=teacher.view(1, -1, 32, 32)
        )
        visible = x.clone()
        if decoder == "diffusion":
            visible[:, 147:] = cfg.mask_id
        h, _, _ = m.denoise(visible.view_as(blocks), x.new_full((1, 8), 4), rot, plan, bank)
        return m.logits(h[:, 4, 19]), chosen[:, :5], aux.state_cost, state.latent

    original = inspect(ids, clean)
    changed = inspect(other, clean)
    alternate = inspect(ids, noisy_target)
    for field in (0, 1):
        torch.testing.assert_close(original[field], changed[field], rtol=0, atol=0)
    for field in (0, 1, 3):
        torch.testing.assert_close(original[field], alternate[field], rtol=0, atol=0)
    assert not torch.equal(original[2], alternate[2])
    loss = m(
        ids,
        *A.corruption(ids, torch.zeros_like(ids, dtype=torch.bool), 41, decoder=decoder),
        teacher=clean,
        seeds=[83],
        segment=64,
        group=2,
    )
    sum(x.sum() for x in loss).backward()
    assert clean.grad is None


@pytest.mark.parametrize("family", ["dense", "window", "linear", "sparse", "hybrid"])
@torch.no_grad()
def test_control_prefix(family):
    torch.manual_seed(855)
    m = controls.build_model(controls.preset("tiny", family=family)).eval()
    ids = torch.randint(0, 96, (1, 256))
    other = ids.clone()
    other[:, 147:] = (other[:, 147:] + 17) % 96
    left, _ = m.hidden_causal(ids)
    right, _ = m.hidden_causal(other)
    torch.testing.assert_close(left[:, :148], right[:, :148], rtol=0, atol=0)
