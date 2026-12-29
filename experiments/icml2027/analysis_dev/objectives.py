"""Evaluate the preregistered six-arm development screen. No ranking from test data."""

import argparse
from pathlib import Path

import numpy as np
from data import read, save, check
from evaluate import DOMAINS
from ops import report

DESIGN = {
    "a0r0": (False, False, 0.01),
    "a0r1": (False, True, 0.01),
    "a1r0": (True, False, 0.01),
    "a1r1": (True, True, 0.01),
    "a1r1-w5": (True, True, 0.05),
    "a1r1-w10": (True, True, 0.10),
}

# Signs are treatment minus reference. Lower losses and higher recovery are better.
CONTRASTS = {
    "answer_main": [-0.5, -0.5, 0.5, 0.5, 0, 0],
    "router_main": [-0.5, 0.5, -0.5, 0.5, 0, 0],
    "interaction": [1, -1, -1, 1, 0, 0],
    "w5_minus_w1": [0, 0, 0, -1, 1, 0],
    "w10_minus_w1": [0, 0, 0, -1, 0, 1],
}


def paired_panel(row, trials):
    # Every row in a stratum is one document. All models reuse the same seed,
    # panel commitment and generator. The gap check catches misaligned bindings.
    lang = sorted(row, key=lambda r: (DOMAINS.index(r["domain"]), r["id"]))
    links = sorted(trials, key=lambda r: (DOMAINS.index(r["domain"]), r["id"]))
    for group, domains, size in ((lang, DOMAINS, 64), (links, DOMAINS[:2], 20)):
        check(
            [(r["domain"], r["id"]) for r in group]
            == [(d, i) for d in domains for i in range(size)],
            "inventory",
        )
    check(
        all(r[k] in (0, 1) for r in links for k in ("exact", "removed", "region_hit", "hit")),
        "invalid recovery",
    )
    m = dict(
        short_ce=np.array([r["short"][0] for r in lang]).reshape(4, 64),
        masked_ce=np.array([r["long"][0] for r in lang]).reshape(4, 64),
        block_start_nll=np.array([r["long"][1] for r in lang]).reshape(4, 64),
        linked_first_nll=np.array([r["nll"] for r in links]).reshape(2, 20),
        net=np.array([r["exact"] - r["removed"] for r in links]).reshape(2, 20),
        region=np.array([r["region_hit"] for r in links]).reshape(2, 20),
        page=np.array([r["hit"] for r in links]).reshape(2, 20),
    )
    check(all(np.isfinite(x).all() for x in m.values()), "nonfinite endpoint")
    return m, [r["gap"] for r in links]


def summarize(x):
    strata, count = x.shape
    ids = np.random.default_rng(42).integers(count, size=(strata, 10000, count))
    means = x[np.arange(strata)[:, None, None], ids].mean((0, 2))
    return dict(
        estimate=float(x.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
        domains=dict(zip(DOMAINS[:strata], x.mean(1).tolist(), strict=True)),
    )


def rank(metrics):
    check(set(metrics) == set(DESIGN), "incomplete screen")
    short = metrics["a0r0"]["short_ce"].mean(1)
    check(np.all(short > 0.0), "short reference")
    rows = {}
    for key in DESIGN:
        m = metrics[key]
        ratios = m["short_ce"].mean(1) / short
        rows[key] = dict(
            eligible=bool((ratios <= 1.02).all()),
            short_relative=dict(zip(DOMAINS, (ratios - 1).tolist(), strict=True)),
            linked_first_nll=float(m["linked_first_nll"].mean()),
            block_start_nll=float(m["block_start_nll"].mean()),
            masked_ce=float(m["masked_ce"].mean()),
            net_count=int(m["net"].sum()),
            region_count=int(m["region"].sum()),
            selected_count=int(m["page"].sum()),
        )

    def order(k):
        row = rows[k]
        return -row["net_count"], row["linked_first_nll"], row["block_start_nll"], k

    return rows, sorted((k for k in DESIGN if rows[k]["eligible"]), key=order)


def compare(metrics):
    rows, order = rank(metrics)
    matrix = {k: np.stack([metrics[arm][k] for arm in DESIGN]) for k in metrics["a0r0"]}

    def effects(c):
        return {k: summarize(np.einsum("i,ijk->jk", c, x)) for k, x in matrix.items()}

    contrasts = {k: effects(c) for k, c in CONTRASTS.items()}
    for i, k in enumerate(DESIGN):
        if i:
            contrasts[k + "_minus_a0r0"] = effects(np.eye(6)[i] - np.eye(6)[0])
    return dict(
        split="development",
        endpoint=512,
        positions=268435456,
        arms=rows,
        eligible_order=order,
        objective=order[0],
        contrasts=contrasts,
        bootstrap=dict(unit="document", strata="domain", draws=10000, seed=42),
        claim="exploratory objective selection only",
    )


def screen(private):
    traces, metrics = {}, {}
    shared, gaps = None, None
    for arm, expected in DESIGN.items():
        name = "obj-" + arm + "-s42"
        trace = report.objective(private, name)
        run = private / "results" / name
        side = read(run / "step-000512.json")
        recipe = dict(side["recipe"])
        check(recipe.pop("id") == name and trace["step"] == 512, "wrong arm")
        check(
            (recipe.pop("answer_norm"), recipe.pop("router_norm"), recipe.pop("answer_weight"))
            == expected,
            "objective",
        )
        check(
            recipe["seed"] == 42
            and recipe["router_weight"] == 0.05
            and trace["positions"] == 268435456
            and side["sha256"] == trace["checkpoint"]
            and trace["receipt"]["commit"].startswith("c069587"),
            "protocol",
        )
        signature = [recipe, trace["receipt"]["release"]] + [
            side[k] for k in ("data", "screen", "config", "source", "inventory", "long_dev")
        ]
        doc = read(run / "dev-512.json")
        scores, gap = paired_panel(doc["rows"], doc["trials"])
        if shared is not None:
            check(shared == signature and gaps == gap, "different data, models or pairs")
        shared, gaps = signature, gap
        metrics[arm], traces[arm] = scores, trace
    summary = compare(metrics)
    summary["checkpoints"] = {k: v["checkpoint"] for k, v in traces.items()}
    return summary, traces


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result, jobs = screen(args.private)
    args.out.mkdir(exist_ok=False, parents=True)
    for key, trace in jobs.items():
        save(args.out / f"obj-{key}-s42.json", trace)
    save(args.out / "objectives.json", result)
