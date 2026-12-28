"""Development-only rank scoring. No stand-alone evaluation entry point."""

import numpy as np
import torch
from torch.nn import functional as F
from data import PANEL, check, sha, Bundle, read
from statistics import mean

DOMAINS = ("english", "chinese", "math", "qa")


def language_indices(rows):
    result = [
        [i for i, row in enumerate(rows) if row["domain"] == domain] for domain in ("en", "zh")
    ]
    check(len(rows) == 40 and all(len(ids) == 20 for ids in result), "invalid language inventory")
    return result


def panel(root):
    p = root.parent / "hl-round2/panel/panel.u32"
    check(sha(p) == PANEL, "development panel changed")
    return np.memmap(p, mode="r", dtype="<u4").reshape(4, 64, 16896)


@torch.no_grad()
def language(m, seq):
    # Eight identical held-out blocks. No clean token in the current block enters its own plan.
    b = len(seq)
    past = m.commit(seq[:, :-256])
    x = seq[:, -256:].reshape(b, 8, 32)
    rot = m.rotation(x, seq.size(1) - 256)
    plan, bank, _, _, _ = m.prepare(x, rot, False, False, past)
    h, _, mass = m.denoise(
        torch.full_like(x, m.cfg.mask_id), x.new_full((b, 8), 4), rot, plan, bank
    )
    loss = torch.cat(
        [
            m._ce(a, y)
            for a, y in zip(h.flatten(0, 2).split(128), x.flatten().split(128), strict=True)
        ]
    ).view(b, 8, 32)
    first = m.logits(h[:, :, 0]).argmax(-1)
    return torch.stack(
        [
            loss.mean((1, 2)),
            loss[:, :, 0].mean(1),
            (first == x[:, :, 0]).float().mean(1),
            mass.expand(b),
        ],
        1,
    ).tolist()


def probe(doc, n, j, seed):
    # Fresh bindings absent from the unmodified prefix.
    rng = np.random.default_rng(seed)
    base = doc[: n - 32].copy()
    raw = base.tobytes()
    pool = np.unique(base)
    for attempt in range(256):
        key, ans, alt, other, fixed = np.split(
            rng.choice(pool, size=28, replace=False), [8, 12, 16, 24]
        )
        if all(x.tobytes() not in raw for x in (key, ans, alt, other, fixed)):
            break
    else:
        raise ValueError("ambiguous evidence")
    pos = 128 * int((0.5 + j % 10) / 10 * (n // 128 - 3))
    if n == 524288:
        pos = 128 * int((0.5 + j % 10) / 10 * (n // 256 - 3))
    base[-8:] = key
    trials = np.tile(base, (4, 1))
    trials[[0, 2, 3], pos : pos + 12] = np.r_[key, ans]
    trials[[2, 3], -256:-244] = np.r_[other, fixed]
    trials[[2, 3], -128:-116] = np.r_[key, alt]
    trials[3, -8:] = other
    return trials, np.stack([ans, ans, alt, fixed]), pos


@torch.no_grad()
def evaluate(m, root, rank, world, n, retrieve=True):
    dev = panel(root)
    device = m.bos.device
    rows = []

    def tensor(x):
        return torch.as_tensor(x.astype("int64"), device=device)

    for d, domain in enumerate(DOMAINS):
        for start in range(rank * 2, 64, world * 2):
            data = tensor(dev[d, start : start + 2, :16384])
            metrics = [language(m, data[:, -cap:]) for cap in (4096, 16384)]
            for i in range(len(data)):
                rows.append(
                    dict(domain=domain, id=start + i, short=metrics[0][i], long=metrics[1][i])
                )
    trials = []
    if retrieve:
        extended = Bundle(root / "long-dev") if n > 16384 else None
        if extended:
            indices = language_indices(extended.rows)
        for d, domain in enumerate(DOMAINS[:2]):
            for j in range(rank, 20, world):
                doc = extended.x[indices[d][j]] if extended else dev[d, j]
                inputs, targets, pos = probe(doc, n, j, 4200 + d * 100 + j)
                ok = []
                primary = None
                for i, x in enumerate(inputs):
                    state = m.commit(tensor(x[None]))
                    diag = {}
                    first, y, ids, mass = m.predict(state, seed=9000 + d * 20 + j, diagnostics=diag)
                    check(
                        torch.isfinite(first).all().item() and torch.isfinite(mass).item(),
                        "bad generation",
                    )
                    ok.append(int(np.array_equal(y[0, :4].tolist(), targets[i])))
                    if i == 0:
                        primary = dict(
                            region_hit=int(pos // 128 in diag["regions"][0, 0].tolist()),
                            hit=int(pos // 16 in ids[0].tolist()),
                            first=int(first.argmax(-1).item() == targets[i, 0]),
                            nll=F.cross_entropy(first, tensor(targets[i, :1])).item(),
                            background=mass.item(),
                        )
                gap = n - 40 - (pos + 12)
                check(n != 524288 or gap > 262144, "short distance")
                trials.append(
                    dict(
                        domain=domain,
                        id=j,
                        gap=gap,
                        exact=ok[0],
                        removed=ok[1],
                        latest=ok[2],
                        unrelated=ok[3],
                        **primary,
                    )
                )
    return dict(rows=rows, trials=trials)


def aggregate(parts):
    rows = sorted([x for p in parts for x in p["rows"]], key=lambda x: (x["domain"], x["id"]))
    trials = [x for p in parts for x in p["trials"]]
    check(len(rows) == len({(x["domain"], x["id"]) for x in rows}) == 256, "missing dev scores")
    out = {}
    for d in DOMAINS:
        a = [x for x in rows if x["domain"] == d]
        check(len(a) == 64, "domain count")
        v = out[d] = {key: np.mean([x[key] for x in a], 0).tolist() for key in ("long", "short")}
        check(np.isfinite([v["long"], v["short"]]).all(), "nonfinite dev score")
        if trials and d in DOMAINS[:2]:
            r = [x for x in trials if x["domain"] == d]
            check(len(r) == len({x["id"] for x in r}) == 20, "incomplete retrieval")
            v.update(
                {
                    k: sum(x[k] for x in r)
                    for k in (
                        "region_hit",
                        "hit",
                        "exact",
                        "removed",
                        "first",
                        "latest",
                        "unrelated",
                    )
                }
            )
            v.update(
                net=v["exact"] - v["removed"],
                mean_nll=mean(x["nll"] for x in r),
                min_gap=min(x["gap"] for x in r),
            )
    return dict(
        domains=out,
        denoise=mean(x["long"][0] for x in rows),
        first=mean(x["long"][1] for x in rows),
        rows=rows,
        trials=trials,
    )


def gate(report, reference):
    for d in DOMAINS[:2]:
        v = report["domains"][d]
        if (
            v["region_hit"] < 14
            or v["net"] < 2
            or v["short"][0] > 1.02 * reference["domains"][d]["short"][0]
        ):
            return False
    return True


def select(a, b):
    rng = np.random.default_rng(42)
    check(
        [(x["domain"], x["id"]) for x in a["rows"]] == [(x["domain"], x["id"]) for x in b["rows"]],
        "unmatched",
    )
    delta = np.array(
        [x["long"][0] - y["long"][0] for x, y in zip(a["rows"], b["rows"], strict=True)]
    ).reshape(4, 64)
    draws = sum(v[rng.integers(0, 64, (10000, 64))].mean(1) for v in delta) / 4
    lo, hi = np.quantile(draws, [0.025, 0.975])

    def key(r):
        return (-sum(r["domains"][d]["net"] for d in DOMAINS[:2]), r["hours"])

    winner = (
        "B"
        if lo > 0
        else "A" if hi < 0 else min(("A", "B"), key=lambda k: key(a if k == "A" else b))
    )
    return dict(
        winner=winner,
        delta_A_minus_B=delta.mean(),
        ci=[lo, hi],
        rule="loss" if lo > 0 or hi < 0 else "net recovery, then cost",
    )
