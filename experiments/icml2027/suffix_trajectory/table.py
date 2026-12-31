"""Audit all linked means and format the registered training-history comparison."""

from hashlib import sha256
from pathlib import Path
import json
import math

from . import EFFECTS, INTERACTIONS, LAYOUT, CONTEXTS, READERS

HERE = Path(__file__).resolve().parent
PIN = "95fdff75cd302df50b8b351d73a37d92cb54887f625e89b1e816165c80ce9110"


def require(test):
    if not test:
        raise ValueError("inconsistent training-history change")


def load(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin)
    return json.loads(raw)


def check(t, histories):
    """Reconcile every score against its own endpoints before rendering."""
    require(t["steps"] == [8954, 10882] and t["eligible_for_selection"] is False)
    require(
        t["direction"] == "late_minus_early"
        and t["pairs"] == 55
        and t["draws"] == 10000
    )
    changed = t["results"]
    require(set(changed) == set(READERS) | {"paired_" + k for k in CONTEXTS})
    total = 0
    for group, by_position in changed.items():
        paired = group.startswith("paired_")
        context = group.split("_", 1)[1]
        require(set(by_position) == {"all", "first", "later"})
        for part, stats in by_position.items():
            require(set(stats) == set(INTERACTIONS if paired else EFFECTS))
            for effect, d in stats.items():
                low, high = d["ci95"]
                require(math.isfinite(low) and math.isfinite(high) and low <= high)
                for field in ["mean", *(k for k, n in LAYOUT)]:

                    def get(record):
                        return (
                            record["mean"]
                            if field == "mean"
                            else record["by_domain"][field]
                        )

                    def prior(x):
                        def item(arm, key):
                            return get(x["scores"][arm + "_" + context][part][key])

                        if paired:
                            key = INTERACTIONS[effect]
                            return item("F2", key) - item("F1", key)
                        return get(x["scores"][group][part][effect])

                    a, b = map(prior, histories)
                    require(math.isclose(get(d), b - a, rel_tol=0, abs_tol=1e-12))
                    total += 1
    require(total == 390)
    return total


def estimate(d):
    low, high = d["ci95"]
    return f'{d["mean"]:+.5f} [{low:+.5f}, {high:+.5f}]'


def report():
    change = load(HERE / "change.json", PIN)
    h = [
        load(HERE.parent / "suffix_history" / f"f2-f1-{s}.json", pin)
        for s, pin in zip(change["steps"], change["histories"], strict=True)
    ]
    check(change, h)
    yield "# Change in the value of older sparse history"
    yield ""
    yield "[8,954](../suffix_history/f2-f1-8954.json) · [10,882](../suffix_history/f2-f1-10882.json) · [Paired changes](change.json) · [Design](DESIGN.md)"
    yield ""
    yield "All effects are in nats per target. A positive length gain favors 65K over 16K sparse history. A positive swap cost means exchanging the older region hurt. The change column pairs each target before resampling the same 55 within-domain pairs 10,000 times. Intervals are pointwise 95% estimates on one seed. Both endpoints use the same 110 training histories."
    names = dict(
        posterior_length="Length gain",
        posterior_swap="Swap cost",
        over_fixed="Advantage over fixed Q",
        extra="Extra length gain over fixed Q",
        posterior_gain="Gain over neural base",
    )
    for ctx in CONTEXTS:
        yield ""
        yield "## " + (
            "Native 16K neural base" if ctx == "native16" else "Cued 65K neural base"
        )
        yield ""
        yield "| Reader | Measure | 8,954 | 10,882 | Late minus early |"
        yield "|---|---|---:|---:|---:|"
        for arm in ("F2", "F1"):
            group = arm + "_" + ctx
            for key in EFFECTS:
                a, b = [estimate(x["scores"][group]["all"][key]) for x in h]
                diff = estimate(change["results"][group]["all"][key])
                yield f"| {arm} | {names[key]} | {a} | {b} | {diff} |"
        yield ""
        yield "| F2 change minus F1 change | All targets | First in block | Later in block |"
        yield "|---|---:|---:|---:|"
        for key, effect in INTERACTIONS.items():
            row = change["results"]["paired_" + ctx]
            cells = [estimate(row[p][key]) for p in ("all", "first", "later")]
            yield "| " + names[effect] + " | " + " | ".join(cells) + " |"
    yield ""
    yield "The JSON report includes both block positions, the pooled estimate and all four domain means for each comparison. The table generator checked all 390 mean differences against the two pinned endpoints. Intervals come from the paired analysis. These observations cannot isolate a causal training effect or support promotion."


if __name__ == "__main__":
    print("\n".join(report()))
