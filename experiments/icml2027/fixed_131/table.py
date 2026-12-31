"""Verify public references, then print the fixed-window estimates from an anchored report."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math

from window_gain import ARMS, require
from . import BASE, DESIGN, FAMILY, HERE, STATES, STEPS, WIDTH, grid


def read(path, pin):
    require(path.is_file() and not path.is_symlink(), "missing public file")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "wrong public digest")
    return json.loads(raw)


def equal(a, b):
    require(math.isclose(a, b, abs_tol=1e-11, rel_tol=1e-11), "inconsistent aggregate")


def numbers(z):
    m = z["mean"]
    lo, hi = z["ci95"]
    e, c = (z["by_domain"][k] for k in ("english", "chinese"))
    equal(m, (e + c) / 2)
    require(all(math.isfinite(x) for x in (m, e, c, lo, hi)) and lo <= hi, "interval")
    return m


def check_results(z, step):
    levels = z["levels"]
    gains = {}
    for k in grid(step):
        arms = levels[str(k)]
        require(set(arms) == set(ARMS), "missing readers")
        for a in ARMS:
            r = arms[a]
            q = r["gain"]
            g = gains[k, a] = numbers(q["all"])
            equal(numbers(r["nll_4k"]) - numbers(r["nll_131k"]), g)
            equal(numbers(q["first"]) + 31 * numbers(q["later"]), 32 * g)

    for left in grid(step)[:-1]:
        key = f"{left}-{step}"
        for a, change in z["changes"][key].items():
            for m in ("nll_4k", "nll_131k"):
                equal(
                    numbers(change[m]["all"]),
                    levels[str(left)][a][m]["mean"] - levels[str(step)][a][m]["mean"],
                )
            equal(numbers(change["gain"]), gains[step, a] - gains[left, a])
            for name, n in (("all", 40), ("english", 20), ("chinese", 20)):
                rev = change["revision"][name]
                tab = rev["transitions"]
                require(
                    len(tab) == 3
                    and all(len(row) == 3 for row in tab)
                    and all(type(t) is int and t >= 0 for row in tab for t in row)
                    and sum(map(sum, tab)) == n
                    and rev["learned"] == tab[1][0] + tab[2][0]
                    and rev["lost"] == sum(tab[0][1:]),
                    "revision transitions",
                )
                for i, label in enumerate(STATES[:2]):
                    require(
                        sum(tab[i]) == rev["start"][label]
                        and sum(row[i] for row in tab) == rev["end"][label],
                        "revision counts",
                    )
        for family in ("F", "H"):
            group = z["families"][key][family]
            radius = group["radius"]
            require(math.isfinite(radius) and radius >= 0, "band radius")
            one, two = family + "1", family + "2"
            absolute = gains[step, two]
            advantage = absolute - gains[step, one]
            desired = (
                absolute,
                absolute - gains[left, two],
                advantage,
                advantage - (gains[left, two] - gains[left, one]),
            )
            positive = []
            for metric, expected in zip(FAMILY, desired, strict=True):
                row = group["contrasts"][metric]
                m = numbers(row)
                equal(m, expected)
                lo, hi = row["band95"]
                equal(lo, m - radius)
                equal(hi, m + radius)
                positive.append(lo > 0)
            require(
                group["absolute_supported"] == positive[0]
                and group["absolute_and_change"] == all(positive[:2])
                and group["two_read_advantage_and_change"] == all(positive[2:]),
                "decision",
            )


def load(step, pin):
    d = read(HERE / "evidence" / f"step-{step}.json", pin)
    require(
        d["version"] == "fixed-131-v1"
        and d["width"] == WIDTH
        and d["seed"] == 42
        and d["step"] == step
        and d["split"] == "development"
        and d["primary"] is (step == 11650)
        and d["exploratory"] is True
        and d["transitions"] == list(STATES)
        and d["design"]
        == DESIGN
        == sha256((HERE / "DESIGN.md").read_bytes()).hexdigest()
        and d["code"]
        == {
            k: sha256((HERE / k).read_bytes()).hexdigest()
            for k in ("__main__.py", "__init__.py")
        },
        "changed study",
    )
    for k in grid(step):
        for a in ARMS:
            r = d["readers"][str(k)][a]
            b = read(
                HERE.parent / "boundary_snapshot" / "evidence" / f"{a}-{k}.json",
                r["boundary"],
            )
            require(
                b["arm"] == a
                and b["step"] == k
                and b["width"] == STEPS[k]
                and b["checkpoint"] == r["checkpoint"]
                and b["reported_gate"] is True
                and b["positions"] == r["positions"]
                and b["sidecars"]["development"] == r["primary"]
                and b["sidecars"]["development" if k == 11394 else "extra"]
                == r["panel"],
                "changed gates",
            )
    check_results(d["results"], step)
    return d


def show(v, interval="ci95"):
    lo, hi = v[interval]
    return f'{v["mean"]:+.5f} [{lo:+.5f}, {hi:+.5f}]'


def lines(d):
    step = d["step"]
    z = d["results"]
    yield "# Prediction at 131K as training width increases"
    yield ""
    yield (
        f"[Analysis plan](DESIGN.md) · [Aggregate](evidence/step-{step}.json) · "
        "[Training gates](../gate_margins/DECISIONS.md)"
    )
    yield ""
    yield "## Same 40 histories and same targets at every checkpoint"
    yield ""
    yield (
        "Gain is 4K minus 131K NLL in nats per target. Negative values favor cropping. "
        "First covers the first slot in each 32-token block and later covers the other 31. "
        "Brackets give paired 95% intervals by history."
    )
    yield ""
    yield "| Step | Reader | 4K | 131K | Gain [95%] | First | Later |"
    yield "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"
    for k in grid(step):
        for a in ARMS:
            r = z["levels"][str(k)][a]
            g = r["gain"]
            yield (
                f'| {k:,} | {a} | {r["nll_4k"]["mean"]:.5f} | {r["nll_131k"]["mean"]:.5f} | '
                f'{show(g["all"])} | {g["first"]["mean"]:+.5f} | {g["later"]["mean"]:+.5f} |'
            )
    yield ""
    yield "## Does training with a second query improve that gain?"
    yield ""
    yield (
        "Each band covers four comparisons in one family and time interval. Absolute and change "
        "use the two-query reader. Advantage subtracts its one-query control at the later step. "
        "Interaction subtracts the earlier advantage. A positive gain from the additional "
        "query can occur while both readers still perform better on cropped inputs."
    )
    yield ""
    yield "| Steps | Pair | Contrast | Estimate [95% band] | Pointwise 95% |"
    yield "| --- | --- | --- | ---: | ---: |"
    for key, study in z["families"].items():
        for family in ("F", "H"):
            for label in FAMILY:
                r = study[family]["contrasts"][label]
                lo, hi = r["ci95"]
                yield (
                    f'| {key} | {family}2 vs {family}1 | {label} | {show(r,"band95")} | '
                    f"[{lo:+.5f}, {hi:+.5f}] |"
                )
    yield ""
    yield "## Two lengths at the same weights"
    yield ""
    yield (
        "Positive differences favor the longer view. For each evaluation length the prefix "
        "ends at the same 256 targets. The steps cover different length comparisons."
    )
    yield ""
    yield "| Step | Difference | Reader | All slots [95%] | First | Later |"
    yield "| ---: | --- | --- | ---: | ---: | ---: |"
    for key, entries in z["adjacent"].items():
        label = "65K minus 131K" if int(key) == BASE else "131K minus 262K"
        for a in ARMS:
            r = entries[a]
            yield (
                f'| {int(key):,} | {label} | {a} | {show(r["all"])} | '
                f'{r["first"]["mean"]:+.5f} | {r["later"]["mean"]:+.5f} |'
            )
    yield ""
    yield "## Fixed injection cases"
    yield ""
    yield (
        "Each row counts 40 separate cases. Gained and lost count switches into and out of "
        "the latest answer. The last two outcomes compare answering with and without evidence "
        "at the later checkpoint. An exact answer can come from copying."
    )
    yield ""
    yield "| Steps | Reader | Latest before | Latest after | Gained | Lost | Stale after | Exact | Removed |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for key, part in z["changes"].items():
        for a in ARMS:
            r = part[a]["revision"]["all"]
            end = r["end"]
            yield (
                f'| {key} | {a} | {r["start"]["latest"]} | {end["latest"]} | {r["learned"]} | '
                f'{r["lost"]} | {end["stale"]} | {end["exact"]} | {end["removed"]} |'
            )
    yield ""
    yield (
        "All estimates use one seed and repeatedly inspected constructed development data. "
        "Time, learning rate, data and training width changed together."
    )


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--step", type=int, required=True, choices=(11394, 11650))
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    print("\n".join(lines(load(args.step, args.sha256))))
