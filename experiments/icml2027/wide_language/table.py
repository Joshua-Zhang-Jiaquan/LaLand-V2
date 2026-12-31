"""Check the published measurements and render paired ordinary NLL contrasts."""

import json
from math import isclose, isfinite

from .run import (
    HERE,
    COHORT,
    CASES,
    ANCHORS,
    b,
    require,
    read,
    sha,
    digest,
    verified_boundaries,
)
from window_gain import PAIRS, STRATA


def eq(x, y):
    require(isclose(x, y, abs_tol=2e-12, rel_tol=1e-12), "unreconciled means")


def check(r, step, group, bounds):
    stats = r["results"]
    arms = COHORT[group]
    require(
        r["version"] == "wide-ordinary-v1"
        and stats["arms"] == list(arms)
        and stats["cases"] == CASES
        and stats["targets"] == dict(all=65536, first=2048, later=63488)
        and stats["documents"] == stats["suffix"] == 256
        and stats["draws"] == 10000
        and stats["seed"] == 42
        and stats["split"] == "development"
        and stats["scoring_width"] == 16384
        and stats["short_width"] == 4096
        and stats["progression_checked"] == (18 if group == "all" else 0)
        and b.pin(r["code"])
        and r["training_width"]
        == next(s.width for s in b.cost.STAGES if s.start <= step <= s.end),
        "incorrect design",
    )
    cells = stats["effects"]
    hashes = set()
    require(
        set(cells) == {"first", "all", "later"}
        and all(set(g) == set(cells["all"]) for g in cells.values()),
        "missing segment",
    )
    for label, n, marker in (
        ("current", step, ""),
        ("anchor", ANCHORS[step], "_anchor"),
    ):
        e = r[label]
        require(
            e["step"] == n
            and e["positions"] == b.positions(n)
            and b.pin(e["corpus"])
            and tuple(s["arm"] for s in e["observations"]) == arms,
            "wrong receipt order",
        )
        for obs in e["observations"]:
            a = obs["arm"]
            require(
                obs["step"] == n
                and obs["positions"] == e["positions"]
                and type(obs["size"]) is int
                and obs["size"] > 0
                and all(b.pin(obs[k]) for k in ("sha256", "sidecar", "dev"))
                and obs["sha256"] not in hashes,
                "wrong checkpoint",
            )
            hashes.add(obs["sha256"])
            eq(obs["nll"], cells["all"][a + marker + "_16K"]["mean"])
            if n in b.STOPS:
                d = bounds[a, n]
                require(
                    obs["boundary"] == sha(b.HERE / "evidence" / f"{a}-{n}.json")
                    and obs["sha256"] == d["checkpoint"]
                    and obs["size"] == d["bytes"]
                    and obs["sidecar"] == d["sidecars"]["current"]
                    and obs["dev"] == d["sidecars"]["development"]
                    and obs["nll"] == d["development_nll"],
                    "unlinked boundary",
                )
    for zone, values in cells.items():
        for key, value in values.items():
            groups = value["by_domain"]
            lo, hi = value["ci95"]
            require(
                set(groups) == set(STRATA)
                and all(isfinite(x) for x in (*groups.values(), lo, hi))
                and lo <= hi,
                "malformed interval",
            )
            eq(value["mean"], sum(groups.values()) / 4)
            if zone == "all":
                eq(
                    value["mean"],
                    (cells["first"][key]["mean"] + 31 * cells["later"][key]["mean"])
                    / 32,
                )
        for metric in ("mean", *STRATA):

            def m(k):
                v = values[k]
                return v["mean"] if metric == "mean" else v["by_domain"][metric]

            for a in arms:
                for tag in ("", "_anchor"):
                    eq(
                        m(a + tag + "_context"),
                        m(a + tag + "_4K") - m(a + tag + "_16K"),
                    )
                eq(
                    m(a + "_context_change"),
                    m(a + "_context") - m(a + "_anchor_context"),
                )
                eq(m(a + "_since_profile"), m(a + "_anchor_16K") - m(a + "_16K"))
                eq(m(a + "_4K_since_profile"), m(a + "_anchor_4K") - m(a + "_4K"))
            for left, right in PAIRS:
                if left not in arms or right not in arms:
                    continue
                k = left + "_vs_" + right
                for tag in ("", "_anchor"):
                    eq(m(k + tag), m(right + tag + "_16K") - m(left + tag + "_16K"))
                    eq(
                        m(k + tag + "_context"),
                        m(left + tag + "_context") - m(right + tag + "_context"),
                    )
                eq(m(k + "_change"), m(k) - m(k + "_anchor"))
                eq(
                    m(k + "_context_change"),
                    m(k + "_context") - m(k + "_anchor_context"),
                )
    return r


def inventory():
    bounds = verified_boundaries()
    pins = json.loads((HERE / "pins.json").read_bytes())
    require(
        pins and set(pins) == {p.name for p in (HERE / "evidence").glob("*.json")},
        "changed evidence list",
    )
    out = {}
    for stem, pin in pins.items():
        g, n = stem.removesuffix(".json").split("-")
        require(
            stem == f"{g}-{int(n)}.json"
            and g in COHORT
            and int(n) in ANCHORS
            and b.pin(pin),
            "unknown stage",
        )
        r = read(HERE / "evidence" / stem, pin)
        out[int(n), g] = check(r, int(n), g, bounds)
    for (n, g), r in out.items():
        if g == "all" or (n, "all") not in out:
            continue
        full = out[n, "all"]
        for j in ("anchor", "current"):
            require(
                full[j]["corpus"] == r[j]["corpus"]
                and all(o in full[j]["observations"] for o in r[j]["observations"]),
                "changed snapshots",
            )
        for zone, cells in r["results"]["effects"].items():
            for name, cell in cells.items():
                v = full["results"]["effects"][zone][name]
                for x, y in zip(
                    [cell["mean"], *cell["ci95"]], [v["mean"], *v["ci95"]], strict=True
                ):
                    eq(x, y)
    return out


def interval(x):
    lo, hi = x["ci95"]
    return f'{x["mean"]:+.5f} [{lo:+.5f}, {hi:+.5f}]'


def render(out):
    print("# Ordinary language modeling during longer training\n")
    print(
        "All models use the same 256 development documents. The long scoring window always ends at 16,384 tokens. "
        "Positive loss differences favor the left reader. Changes compare the difference with the stated earlier step. "
        "Extra context gain measures the left reader’s additional improvement from 4K to 16K. "
        "Brackets show paired 95% intervals conditional on this training seed.\n"
    )
    print(
        "| Step | Training width | Earlier step | Readers | Left NLL | Right NLL | Right minus left | Change | Extra context gain |"
    )
    print("|---:|---:|---:|---|---:|---:|---|---|---|")
    for (n, g), r in sorted(out.items()):
        if g != "all" and (n, "all") in out:
            continue
        v = r["results"]["effects"]["all"]
        for l, a in PAIRS:
            key = l + "_vs_" + a
            if key not in v:
                continue
            print(
                f'| [{n:,}](evidence/{g}-{n}.json) | {r["training_width"]:,} | {ANCHORS[n]:,} | {l} vs {a} | '
                f'{v[l+"_16K"]["mean"]:.5f} | {v[a+"_16K"]["mean"]:.5f} | {interval(v[key])} | '
                f'{interval(v[key+"_change"])} | {interval(v[key+"_context"])} |'
            )
    print(
        "\nThe [full receipts](pins.json) also cover the first slot of every 32-token block, "
        "the other slots and the four domain means. These repeated development observations are exploratory."
    )


if __name__ == "__main__":
    render(inventory())
