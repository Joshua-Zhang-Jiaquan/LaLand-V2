"""Prefix-only lexical route coverage on generated IDs and a distributional reference."""

import json
import torch

from architecture import lexical
from architecture.archive import Pages
from .suffix import eligible

VOCAB = 248070
WIDTHS = (3, 4, 8, 16, 64)
LENGTHS = (16384, 65536, 131072, 262144, 524288)
SEEDS = (907, 908, 909)


def generate(kind, length, seed):
    g = torch.Generator().manual_seed(seed)
    count = length // 16
    if kind == "repeated-page":
        return torch.arange(16, dtype=torch.int32)[None, None].expand(1, count, -1).clone()
    if kind == "period-128":
        return (torch.arange(count * 16, dtype=torch.int32) % (128 * 16)).view(1, count, 16)
    if kind not in ("uniform", "small-alphabet", "local-runs"):
        raise ValueError("unknown synthetic distribution")
    n = count if kind != "local-runs" else (count + 7) // 8
    x = torch.randint(
        4096 if kind == "small-alphabet" else VOCAB, (1, n, 16), dtype=torch.int32, generator=g
    )
    if kind == "local-runs":
        x = x.repeat_interleave(8, 1)[:, :count]
    return x


@torch.no_grad()
def routes(x, page_cut=256):
    if page_cut % 2 or page_cut < 2 or x.size(1) % 2:
        raise ValueError("align complete blocks")
    ids = index = None
    out = []
    for p in range(0, x.size(1), page_cut):
        chunk = x[:, p : p + page_cut]
        ids = Pages.append(ids, chunk)
        pos = torch.arange(p, p + chunk.size(1), 2)
        candidate, index = lexical.lookup(chunk, pos, p, index, ids, 1, text_vocab=VOCAB)
        chosen = candidate[..., :2].clone()
        assert ((chosen == -1) | ((chosen >= 0) & (chosen < pos[None, :, None] - 1))).all()
        assert ~((chosen[..., 0] == chosen[..., 1]) & (chosen[..., 0] >= 0)).any()
        out.append(chosen)
    return torch.cat(out, 1)


def summarize(chosen, length):
    pos = torch.arange(4, length // 16, 2)
    chosen = chosen[:, 2 : length // 32]
    valid = (chosen >= 0).all(-1)
    ages = pos[None, :, None] - chosen
    result = {}
    for w in WIDTHS:
        lane = eligible(chosen, pos, w)
        old = ((ages > w) & (chosen >= 0)).sum(-1)
        assert torch.equal(lane, valid & (old == 0))
        result[str(w)] = dict(
            both_local=int(lane.sum()),
            one_older=int((valid & (old == 1)).sum()),
            both_older=int((valid & (old == 2)).sum()),
            older_fraction=float((valid & (old > 0)).sum() / valid.sum().double()),
            last_256_older_fraction=float((old[:, -256:] > 0).double().mean()),
        )
    return dict(
        positions=length,
        eligible_to_compare=valid.numel(),
        missing_pair=int((~valid).sum()),
        suffix=result,
    )


def report():
    out = {}
    for kind in ("repeated-page", "period-128", "uniform", "small-alphabet", "local-runs"):
        deterministic = kind in ("repeated-page", "period-128")
        seeds = SEEDS[:1] if deterministic else SEEDS
        selected = torch.cat([routes(generate(kind, max(LENGTHS), seed)) for seed in seeds])
        out[kind] = dict(
            seeds=seeds if not deterministic else [],
            prefixes=[summarize(selected, l) for l in LENGTHS],
        )
    return dict(
        source="synthetic IDs only",
        router="original architecture.lexical.lookup",
        page_cut=256,
        discarded_first_blocks=2,
        unit="fraction of sampled complete promoted pairs containing an older page",
        distributions=out,
        torch_version=str(torch.__version__),
        training_authorized=False,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, allow_nan=False, sort_keys=True))
