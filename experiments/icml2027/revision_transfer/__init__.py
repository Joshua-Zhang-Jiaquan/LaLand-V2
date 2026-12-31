"""Paired outcomes on the two disjoint revision layouts."""

import numpy as np

ARMS = ("F1", "F2", "H1", "H2")
LANGUAGES = ("english", "chinese")
PAIRS = (("H1", "F2"), ("H1", "F1"), ("H2", "F2"), ("F2", "F1"), ("H2", "H1"))
MILESTONES = (128, 2048, 4096, 6144, 8834)
DRAWS = 10000


def check(condition, why):
    if not condition:
        raise ValueError(why)


def required_bits(d, keys):
    vals = tuple(d[k] for k in keys)
    check(all(type(v) is int and v in (0, 1) for v in vals), "wrong binary outcome")
    check(vals[0] + vals[1] <= 1, "incompatible answers")
    return vals


def extract(report):
    direct = []
    linked = []
    direct_side = []
    address = []
    for r in report["trials"]:
        bits = required_bits(
            r, ("latest", "stale", "exact", "removed", "unrelated", "hit")
        )
        direct.append(bits[:2])
        direct_side.append((r["domain"], r["id"], r["source"], r["gap"], bits[-1]))
    check(
        [(d, i) for d, i, *_ in direct_side]
        == [(d, i) for d in LANGUAGES for i in range(20)],
        "wrong direct roster",
    )
    linked_side = []
    for r in report["linked"]["records"]:
        if r["task"] != "update":
            continue
        linked_side.append((r["domain"], r["id"], r["fingerprint"]))
        answers = r["answers"]
        check(
            len(answers) == 16 and [z["query"] for z in answers] == list(range(16)),
            "incomplete linked document",
        )
        for a in answers:
            check(
                a["pages"] == 1
                and a["tokens"] == 4
                and all(
                    type(a[k]) is int and a[k] in (0, 1)
                    for k in ("selected", "stale_page", "shortlist", "region")
                ),
                "wrong revision support",
            )
            address.append(
                (a["selected"], a["stale_page"], a["shortlist"], a["region"])
            )
            linked.append(required_bits(a["learned"], ("exact", "stale")))
    check(
        [(d, i) for d, i, *_ in linked_side]
        == [(d, i) for d in LANGUAGES for i in range(23, 36, 4)],
        "incorrect linked records",
    )
    controls = {
        k: sum(t[k] for t in report["trials"])
        for k in ("exact", "removed", "unrelated", "hit")
    }
    cover = {
        "both": sum(new * old for new, old, *_ in address),
        "latest_only": sum(new * (1 - old) for new, old, *_ in address),
        "stale_only": sum((1 - new) * old for new, old, *_ in address),
        "neither": sum((1 - new) * (1 - old) for new, old, *_ in address),
    }
    arrays = dict(
        direct=np.asarray(direct).reshape(2, 20, 1, 2),
        linked=np.asarray(linked).reshape(2, 4, 16, 2),
    )
    return (direct_side, linked_side, address), arrays, controls, cover


def describe(x):
    check(
        x.shape in ((2, 4, 16, 2), (2, 20, 1, 2))
        and np.isin(x, [0, 1]).all()
        and (x.sum(-1) <= 1).all(),
        "unexpected revision tensor",
    )

    def counts(z):
        good, stale = z.sum(axis=(0, 1)).tolist()
        return dict(
            latest=good, stale=stale, other=z.shape[0] * z.shape[1] - good - stale
        )

    return dict(
        total=counts(x.reshape(-1, 1, 2)),
        languages={lang: counts(d) for lang, d in zip(LANGUAGES, x, strict=True)},
    )


def paired(a, b):
    check(a.shape == b.shape, "different rosters")
    describe(a)
    describe(b)
    diff = (a.astype(np.int64) - b.astype(np.int64)) * np.array([1, -1])
    n = diff.shape[1]
    draws = np.random.default_rng(42).integers(n, size=(DRAWS, 2, n))
    x = diff.mean(2)
    sampled = (x[0, draws[:, 0]].mean(1) + x[1, draws[:, 1]].mean(1)) / 2
    interval = np.quantile(sampled, [0.025, 0.975], axis=0)
    out = {}
    for j, k in enumerate(("latest_gain", "stale_reduction")):
        z = diff[..., j]
        out[k] = dict(
            better=int((z > 0).sum()),
            worse=int((z < 0).sum()),
            equal=int((z == 0).sum()),
            gain=float(z.mean()),
            interval=interval[:, j].tolist(),
            languages={
                lang: float(g.mean()) for lang, g in zip(LANGUAGES, z, strict=True)
            },
        )
    return out


def summarize(reports, meta):
    check(set(reports) == set(meta) == set(ARMS), "missing matched reader")
    rosters = {}
    values = {}
    controls = {}
    coverage = {}
    for arm in ARMS:
        rosters[arm], values[arm], controls[arm], coverage[arm] = extract(reports[arm])
    check(
        all(v == rosters["F1"] for v in rosters.values()), "source or support mismatch"
    )
    result = {}
    for k in ("direct", "linked"):
        data = {arm: arrays[k] for arm, arrays in values.items()}
        result[k] = dict(
            documents=40 if k == "direct" else 8,
            questions=40 if k == "direct" else 128,
            observed={r: describe(x) for r, x in data.items()},
            effects={f"{a}_vs_{b}": paired(data[a], data[b]) for a, b in PAIRS},
        )
    # Report every support stratum, including the six questions on which
    # no annotated page reached the copy head in the initial reports.
    hit = np.array(rosters["F1"][2])[:, :2]
    classes = {
        "both": (1, 1),
        "latest_only": (1, 0),
        "stale_only": (0, 1),
        "neither": (0, 0),
    }
    breakdown = {}
    for status, code in classes.items():
        mask = (hit == np.asarray(code)).all(-1)
        check(int(mask.sum()) == coverage["F1"][status], "support count mismatch")
        breakdown[status] = {}
        for arm in ARMS:
            outcomes = values[arm]["linked"].reshape(-1, 2)[mask]
            latest, stale = outcomes.sum(0).tolist()
            breakdown[status][arm] = dict(
                latest=latest, stale=stale, other=int(mask.sum()) - latest - stale
            )
    result["by_support"] = breakdown
    costs = {}
    for a, b in PAIRS:
        x, y = meta[a], meta[b]
        costs[f"{a}_vs_{b}"] = dict(
            relative_update_time=x["update_hours"] / y["update_hours"],
            lower_nll_16k=y["nll_16k"] - x["nll_16k"],
            lower_nll_4k=y["nll_4k"] - x["nll_4k"],
        )
    return dict(**result, controls=controls, support=coverage["F1"], costs=costs)
