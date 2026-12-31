"""Render the registered estimates, checking against published language measurements."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    11136: "716244357671c4ff28aa495e4075ca7a21e19ef565d0052039d431960d7a21b4",
    11264: "6be6b8dd5fb48d795bf8e93e00c368e5c1540dbf6c34a3bb3000bd811985250c",
}
CLOCKS = {"credited_hours": "Optimizer", "trainer_hours": "Trainer"}


def require(ok):
    if not ok:
        raise ValueError("inconsistent stage cost or language evidence")


def read(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected)
    return json.loads(raw)


def near(a, b):
    require(isclose(a, b, abs_tol=2e-12, rel_tol=0))


def check_point(p, group, key, observations):
    n = p["step"]
    one, two = group + "1", group + "2"
    r = p["results"][group][key]
    t = p["clocks"][str(n)][two][key]
    costs = {int(k): v[one][key] for k, v in p["clocks"].items()}
    ordered = [costs[i] for i in sorted(costs)]
    require(all(0 < a < b for a, b in zip(ordered, ordered[1:])))
    require(r["cost"] == t and r["baseline_cost"] == costs[n] and r["treated_step"] == n)
    near(r["relative_overhead"], t / costs[n] - 1)
    low = [s for s, c in costs.items() if c <= t]
    high = [s for s, c in costs.items() if c >= t]
    require(r["bracketed"] == bool(low and high))
    effects = r["effects"]
    points = {"same": (n, n, 0)}
    if r["bracketed"]:
        a, b = max(low), min(high)
        w = (t - costs[a]) / (costs[b] - costs[a]) if b != a else 0
        require([r["earlier"], r["later"], r["earlier_cost"], r["later_cost"]]
                == [a, b, costs[a], costs[b]])
        near(r["later_weight"], w)
        points.update(before=(a, a, 0), after=(b, b, 0), interpolated=(a, b, w))
        require(r["positive_estimate"] == (effects["interpolated"]["long"]["ci95"][0] > 0))
        require(r["positive_both_observed"] ==
                all(effects[stage]["long"]["ci95"][0] > 0 for stage in ("before", "after")))
    else:
        require(r["reason"] == ("before_first" if not low else "stage_exhausted"))
    require(set(points) == set(effects))
    for stage, (a, b, w) in points.items():
        for slots, prefix in (("all", ""), ("first", "first_")):
            for name, column, sign in (("long", "16K", 1), ("short", "4K", 1), ("context", "context", -1)):
                result = effects[stage][prefix + name]
                for domain in (None, "english", "chinese", "math", "qa"):
                    def value(rec):
                        return rec["mean"] if domain is None else rec["by_domain"][domain]

                    left = value(observations[a][slots][one + "_" + column])
                    right = value(observations[b][slots][one + "_" + column])
                    corrected = value(observations[n][slots][two + "_" + column])
                    near(value(result), sign * ((1 - w) * left + w * right - corrected))


def verified(step):
    p = read(HERE / "evidence" / f"step-{step}.json", PINS[step])
    require(p["step"] == step and p["version"] == "wide-clock-v1")
    require(p["split"] == "development" and p["seed"] == 42 and p["draws"] == 10000)
    require([p[k] for k in ("trained_width", "scored_width", "crop", "targets", "parents")]
            == [131072, 16384, 4096, 65536, 256])
    require(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == p["design"])
    require(set(p["inputs"]) == set(p["clocks"]))
    require(sorted(map(int, p["inputs"])) == list(range(11008, step + 129, 128)))
    observations = {}
    for n, pin in p["inputs"].items():
        obs = read(HERE.parent / "wide_language" / "evidence" / f"all-{n}.json", pin)
        require(obs["training_width"] == 131072 and obs["results"]["cases"] == p["ordered"])
        if int(n) == step:
            require(all(x["positions"] == p["positions"] for x in obs["current"]["observations"]))
        observations[int(n)] = obs["results"]["effects"]
    for group in "FH":
        for key in CLOCKS:
            check_point(p, group, key, observations)
    return p


def interval(v):
    a, b = v["ci95"]
    return f"{v['mean']:+.5f} [{a:+.5f}, {b:+.5f}]"


def render():
    yield "# Equal training time during the 131K stage"
    yield ""
    yield "Positive values favor the two-read model. All effects use nats per target. " \
          "The 95% intervals resample documents within four domains at one seed."
    for step in PINS:
        p = verified(step)
        label = "Interim" if step == 11136 else "Primary"
        yield ""
        yield f"## {label} · [step {step:,}](evidence/step-{step}.json) · {p['positions']:,} positions"
        yield ""
        yield "| Pair | Clock | Extra time | Control steps | Later weight | Estimated gain at 16K | Extra gain from 4K to 16K |"
        yield "|---|---|---:|---|---:|---|---|"
        for group in "FH":
            for key, name in CLOCKS.items():
                row = p["results"][group][key]
                s = f"| {group}2 vs {group}1 | {name} | {row['relative_overhead']:+.2%} |"
                if row["bracketed"]:
                    v = row["effects"]["interpolated"]
                    yield (f"{s} {row['earlier']:,}–{row['later']:,} | {row['later_weight']:.3f} | "
                           f"{interval(v['long'])} | {interval(v['context'])} |")
                else:
                    yield f"{s} Outside grid | — | Unavailable | Unavailable |"
        yield ""
        yield "| Pair | Clock | Earlier observed gain at 16K | Later observed gain at 16K | Both lower bounds positive |"
        yield "|---|---|---|---|---|"
        for group in "FH":
            for key, name in CLOCKS.items():
                r = p["results"][group][key]
                if r["bracketed"]:
                    v = r["effects"]
                    yield (f"| {group}2 vs {group}1 | {name} | {interval(v['before']['long'])} | "
                           f"{interval(v['after']['long'])} | {'Yes' if r['positive_both_observed'] else 'No'} |")
    yield ""
    yield "Extra time compares cumulative costs at equal positions. Estimated effects interpolate " \
          "the single-read control per document. Only the bracket endpoints are observed. " \
          "See [method and limitations](README.md)."


if __name__ == "__main__":
    print("\n".join(render()))
