"""Compare lexical distributions on the unedited packet. All case arrays stay in memory."""

import numpy as np
import torch

from signature_gate import core, summary
from . import address, stream
from .address import THETA, ARMS
from .counter import need

BASE = "fallback"
DRAWS = 10000
SEED = 25094


def generator(seed):
    return np.random.Generator(np.random.PCG64(seed))


def fixed(exponents):
    return [
        ("native", 0.0, False),
        ("counts", exponents["counts"], False),
        ("shuffle", exponents["shuffle"], True),
    ]


def grid():
    return [(f"{key}_{n}", t, key == "shuffle") for key in ARMS[1:] for n, t in enumerate(THETA)]


def score(obs, alternatives, targets):
    y = torch.tensor(np.stack([r.ids for r in targets]), dtype=torch.long)
    b = torch.from_numpy(np.stack([r.fallback for r in targets]))
    need(
        y.shape == b.shape == (len(targets), 32)
        and b.dtype == torch.float64
        and (b > 0).all()
        and (b <= 1).all(),
        "fallback input",
    )
    same = obs.ids[:, None, :] == y[:, :4, None]
    idle = -b[:, 4:].log().sum(-1)

    def sums(q):
        need(
            torch.isfinite(q).all() and bool(((q > 0) & (q <= 1 + 1e-12)).all()),
            "not a probability",
        )
        return torch.stack((-q.log().sum(-1), idle), -1).numpy()

    result = {BASE: sums(b[:, :4])}
    for key, mass in alternatives.items():
        support = ((mass / obs.scale[..., None]) * same).sum(-1)
        need((support <= obs.active + 1e-12).all(), "invalid matching mass")
        mixture = (1 - 0.5 * obs.active) * b[:, :4] + 0.5 * support
        result[key] = sums(mixture)
    return result


def lexical(root, role, fit, reader, options):
    rng = generator(25091 if role == "fit" else 25092)
    rows = {k: [] for k in [BASE, *(name for name, _, _ in options)]}
    for j, (exposures, targets) in enumerate(stream.ordinary(root, role, fit), 1):
        raw = address.prepare(exposures, reader, rng)
        arms = raw.arms(options, audit=(j - 1) % 8 == 0)
        loss = score(raw, arms, targets)
        for name, t in loss.items():
            rows[name].append(t.reshape(32, 8, 2).sum(1))
        if j % 24 == 0:
            print("ordinary", role, j * 32, flush=True)
    result = {k: np.concatenate(v) for k, v in rows.items()}
    need(
        all(
            xs.shape == (3072, 2)
            and np.isfinite(xs).all()
            and np.array_equal(xs[:, 1], result[BASE][:, 1])
            for xs in result.values()
        ),
        "different inactive scores",
    )
    return result


def losses(x):
    return dict(
        active=float(x[:, 0].mean() / 32),
        inactive=float(x[:, 1].mean() / 224),
        all=float(x.sum(1).mean() / 256),
    )


def select(values):
    scores = {k: losses(x) for k, x in values.items()}
    choices = {}
    for arm in ARMS[1:]:
        ranked = [scores[f"{arm}_{j}"]["all"] for j in range(len(THETA))]
        choices[arm] = THETA[int(np.argmin(ranked))]
    need(np.array_equal(values["counts_0"], values["shuffle_0"]), "zero intervention mismatch")
    return dict(fitted=choices, metrics=scores)


def intervals(gaps):
    need(gaps.shape == (3072, 2) and np.isfinite(gaps).all(), "one pair per packed row")
    rng = generator(SEED)
    samples = []
    for _ in range(DRAWS // 100):
        index = rng.integers(0, len(gaps), size=(100, len(gaps)))
        samples.append(gaps[index].mean(1))
    observed = gaps.mean(0)
    limits = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0, method="linear")
    return {
        key: dict(
            change=float(observed[j]),
            interval95=limits[:, j].tolist(),
            lower_loss=int((gaps[:, j] < 0).sum()),
            higher_loss=int((gaps[:, j] > 0).sum()),
        )
        for j, key in enumerate(("native", "shuffle"))
    }


def ordinary(values):
    gaps = np.stack(
        [(values["counts"][:, 0] - values[k][:, 0]) / 256 for k in ("native", "shuffle")], axis=1
    )
    return dict(
        rows=3072,
        blocks=24576,
        tokens=786432,
        active=98304,
        inactive=688128,
        scores={k: losses(v) for k, v in values.items()},
        paired=intervals(gaps),
        draws=DRAWS,
        seed=SEED,
    )


def linked_decisions(obs, arms, model, gate):
    keys = [core.vector(k) for k in obs.features.tolist()]
    result = {}
    for name, values in arms.items():
        proposals = address.propose(obs.ids, values, obs.fallback)
        if name == "native":
            need(torch.equal(proposals, obs.original), "original top IDs changed")
        items = []
        for key, ids in zip(keys, proposals.tolist(), strict=True):
            s = model.score(key, core.complete(ids))
            core.signs(key, s, model, gate)
            items.append((key, s, gate.choose(s), ids))
        result[name] = items
    return result


def marginals(items):
    return dict(
        questions=len(items),
        exact=sum(t.correct for t in items),
        complete=sum(t.values is not None for t in items),
        accepted_exact=sum(t.correct and t.passed[1] for t in items),
        accepted_wrong=sum(not t.correct and t.passed[1] for t in items),
    )


def group(rows, choose):
    selected = {k: [t for t in items if choose(t)] for k, items in rows.items()}
    counts = {k: marginals(r) for k, r in selected.items()}
    changes = {}
    for key in ("counts", "shuffle"):
        wins = losses_n = 0
        for new, old in zip(selected[key], selected["native"], strict=True):
            wins += int(new.correct and not old.correct)
            losses_n += int(old.correct and not new.correct)
        changes[key] = dict(wins=wins, losses=losses_n)
    return dict(scores=counts, vs_native=changes)


def linked(root, fit, reader, options, model, gate, prior):
    rng = generator(25093)
    rows = {k: [] for k in ARMS}
    labels = 0
    for exposures, targets in stream.linked(root, fit):
        obs = address.prepare(exposures, reader, rng)
        arms = obs.arms(options, audit=(len(rows["native"]) % 2048 == 0))
        decisions = linked_decisions(obs, arms, model, gate)
        for k, pred in decisions.items():
            for (key, s, passed, ids), r in zip(pred, targets, strict=True):
                hit = summary.correct(ids, r.ids.tolist())
                rows[k].append(summary.Answer(r.task, r.first, key, s, passed, hit))
        labels += sum(int((r.ids >= 0).sum()) for r in targets)
        if len(rows["native"]) % 4096 == 0:
            print("linked", len(rows["native"]), flush=True)
    need(
        labels == prior["labels"] and summary.answers(rows["native"]) == prior["linked"],
        "unmodified linked outcomes changed",
    )
    return dict(
        labels=labels,
        all=group(rows, lambda t: True),
        first=group(rows, lambda t: t.first),
        tasks={key: group(rows, lambda t: t.task == key) for key in summary.TASKS},
    )


def eligible(text, linked_result):
    rows = linked_result["all"]["scores"]
    s = rows["counts"]
    n = rows["native"]
    return bool(
        all(t["interval95"][1] < 0 for t in text["paired"].values())
        and s["exact"] >= n["exact"]
        and s["accepted_exact"] >= n["accepted_exact"]
        and s["accepted_wrong"] <= n["accepted_wrong"]
    )
