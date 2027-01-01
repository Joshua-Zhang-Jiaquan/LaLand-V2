"""Independent scalar replay for sequence likelihoods, without the bootstrap runner."""

import argparse
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

from table import HERE, DESIGN, baseline, check, close, read

ARMS = ("F1", "F2", "H1", "H2")


def score(short, full):
    """Sum the two complete sequence probabilities directly in high precision."""
    with localcontext() as ctx:
        ctx.prec = 40
        x, y = Decimal.from_float(short), Decimal.from_float(full)
        likelihood = ((-256 * x).exp() + (-256 * y).exp()) / 2
        return float(-likelihood.ln() / 256)


def scalars(rows, ordinary):
    domains = ("english", "chinese", "math", "qa") if ordinary else ("english", "chinese")
    n = 64 if ordinary else 20
    check([(r["domain"], r["id"]) for r in rows] == [(d, i) for d in domains for i in range(n)])
    check(all(r["tokens"] == 256 for r in rows))
    short = [r["short"]["nll"] for r in rows]
    full = [r["long"]["nll"] for r in rows]
    check(all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in short + full))
    mix = [score(s, l) for s, l in zip(short, full)]
    gain = [s - m for s, m in zip(short, mix)]
    rescue = [l - m for l, m in zip(full, mix)]
    return dict(
        gain=statistics.fmean(gain),
        rescue=statistics.fmean(rescue),
        short=statistics.fmean(short),
        full=statistics.fmean(full),
        mixture=statistics.fmean(mix),
        median=statistics.median(gain),
        omit_three=statistics.fmean(sorted(gain)[:-3]),
        wins=sum(x > 0 for x in gain),
        losses=sum(x < 0 for x in gain),
        ties=gain.count(0),
        hindsight=statistics.fmean(map(min, short, full)),
        domain_gain={d: statistics.fmean(gain[i * n : (i + 1) * n]) for i, d in enumerate(domains)},
        domain_rescue={
            d: statistics.fmean(rescue[i * n : (i + 1) * n]) for i, d in enumerate(domains)
        },
    )


def verify(root, step, result=None):
    check(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    check(step in baseline.PINS and root.resolve(strict=True) == root)
    ref = read(baseline.HERE / f"evidence/windows-{step}.json", baseline.PINS[step])
    output = {}
    for arm in ARMS:
        path = HERE.parent / f"boundary_snapshot/evidence/{arm}-{step}.json"
        proof = json.loads(path.read_bytes())
        check(proof["arm"] == arm and proof["step"] == step)
        check(proof["checkpoint"] == ref["readers"][arm]["checkpoint"])
        if result is not None:
            check(result["step"] == step and result["design"] == DESIGN)
            check(
                result["source"]["readers"][arm]["boundary"]
                == sha256(path.read_bytes()).hexdigest()
            )
        src = root / f"results/iterative-v4-{arm.lower()}-s42/dev-{step}.json"
        check(src.resolve(strict=True) == src)
        raw = read(src, proof["sidecars"]["development"])
        for field, panel in (("constructed", "constructed"), ("rows", "ordinary")):
            a = raw[field]
            keys = [
                [r[k] for k in ("domain", "id", "span", "source", "suffix", "tokens", "bytes")]
                for r in a
            ]
            d = sha256(json.dumps(keys, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
            b = ref["results"][panel]
            check(d == b["cases"])
            x = scalars(a, field == "rows")
            close(x["short"], b["metrics"]["nll"][arm + "_4k"]["mean"])
            close(x["full"], b["metrics"]["nll"][arm + "_full"]["mean"])
            if result is not None:
                recorded = result["panels"][panel]["levels"][arm]
                for k, v in x.items():
                    if isinstance(v, dict):
                        for lang, mu in v.items():
                            close(recorded[k][lang], mu)
                    else:
                        close(recorded[k], v)
            output[arm, panel] = x
    return output


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=baseline.STEPS, required=True)
    args = parser.parse_args()
    pins = json.loads((HERE / "pins.json").read_bytes())
    item = read(HERE / f"evidence/step-{args.step}.json", pins[str(args.step)])
    verify(args.root, args.step, item)
    print(args.step, "verified four readers, both panels")


if __name__ == "__main__":
    main()
