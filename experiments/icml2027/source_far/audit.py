"""Independent direct-resampling check of the remote-state and feedback estimates."""

from hashlib import sha256
from pathlib import Path
import argparse
import base64
import json
import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = "2ee0410ec6b89dde6496f62646d0791765afb082f96220dbc229d713d88b2736"
PIN = {
    8954: MAIN,
    10882: "d455f27c232f7bed634095385fb26ab006089e942b863c40f2771f99880bba09",
}
STUDY = {
    8954: "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073",
    10882: "3a8fc155c85a1c7014b1f7b41f6f617746ec3202f525650fe490093dc5f996ee",
}
DOMAIN_COUNTS = {"en": 16, "zh": 7, "math": 16, "qa": 16}


def need(condition):
    if not condition:
        raise ValueError("unverified remote comparison")


def load(directory, step=8954):
    need(type(step) is int and step in PIN)
    raw = (HERE / f"evidence/step-{step}.json").read_bytes()
    need(sha256(raw).hexdigest() == PIN[step])
    panel = json.loads(raw)
    need(panel["binding"]["step"] == step and panel["binding"]["study"] == STUDY[step])
    need(panel["binding"]["split"] == "training" and panel["binding"]["seed"] == 42)
    source = (HERE.parent / f"source_65/evidence/step-{step}.json").read_bytes()
    need(sha256(source).hexdigest() == STUDY[step])
    old = json.loads(source)
    need(
        old["binding"]["step"] == step
        and panel["binding"]["receipts"] == old["receipt"]
    )
    need(panel["binding"]["checkpoint"] == old["binding"]["checkpoints"]["F2"])
    files = {"bind.json"} | {f"pair-{i:02d}.json" for i in range(55)}
    need({p.name for p in directory.iterdir()} == files)
    h = sha256()
    a, b = [], []
    for i in range(-1, 55):
        name = f"pair-{i:02d}.json" if i >= 0 else "bind.json"
        p = directory / name
        need(p.is_file() and not p.is_symlink())
        buf = p.read_bytes()
        h.update((sha256(buf).hexdigest() + "  " + name + "\n").encode("ascii"))
        d = json.loads(buf)
        if i < 0:
            need(d == panel["binding"])
        else:
            need(d["index"] == i)
            a.append(
                np.frombuffer(
                    base64.b64decode(d["loss"], validate=True), dtype="<f4"
                ).reshape(2, 26, 8, 32)
            )
            b.append(d["flags"])
    need(h.hexdigest() == panel["receipt"])
    x, f = np.stack(a), np.asarray(b)
    need(x.shape == (55, 2, 26, 8, 32) and np.isfinite(x).all() and (x >= 0).all())
    need(f.shape == (55, 2, 3, 8) and f.dtype == np.bool_)
    return panel["results"], x.astype(np.float64), f


def effects(t):
    c = lambda i: t[:, :, i]
    s, m, h, l, z = (c(i) for i in (0, 3, 5, 6, 7))
    names = {
        "native_gain": s - m,
        "native_gain_off": c(1) - c(4),
        "forced_gain": s - h,
        "forced_gain_off": c(1) - l,
        "forced_gain_zero": c(2) - z,
        "original_linear_gain": (z - l) - (c(2) - c(1)),
        "donated_linear_gain": (c(12) - c(11)) - (c(2) - c(1)),
    }
    for pre, (a, b, u, v, w, f, g) in [
        ("", (8, 9, 10, 11, 12, 17, 18)),
        ("buffered_", (19, 20, 21, 22, 23, 24, 25)),
    ]:
        items = {
            "isolated": (z - l) - (c(w) - c(v)),
            "forced_pointer_off": c(v) - l,
            "forced_zero": c(w) - z,
            "native_identity": c(a) - m,
            "native_identity_off": c(b) - c(4),
            "forced_identity": c(u) - h,
        }
        for kind, i in [("live_", 0), ("off_", 1)]:
            single = c(f + i)
            both = c(a + i)
            items[kind + "feedback_identity"] = (both - single) - (c(3 + i) - c(15 + i))
            items[kind + "feedback_donated"] = single - both
            if not pre:
                items[kind + "feedback_short"] = c(13 + i) - c(i)
                items[kind + "feedback_full"] = c(15 + i) - c(3 + i)
                items[kind + "one_context"] = c(13 + i) - c(15 + i)
                items[kind + "one_identity"] = single - c(15 + i)
                items[kind + "feedback_context"] = (c(i) - c(3 + i)) - (
                    c(13 + i) - c(15 + i)
                )
        names.update({pre + k: value for k, value in items.items()})
    return names


def direct_draws():
    rng = np.random.default_rng(42)
    draws = []
    layout = {}
    start = 0
    for d, n in DOMAIN_COUNTS.items():
        draws.append(start + rng.integers(n, size=(10000, n)))
        layout[d] = slice(start, start + n)
        start += n
    return np.concatenate(draws, 1), layout


def sensitivity(y, layout):
    loo = (y.sum() - y) / (len(y) - 1)
    omitted = {d: float(np.delete(y, sl).mean()) for d, sl in layout.items()}
    domain = [y[sl].mean() for sl in layout.values()]
    return dict(
        pair_min=float(loo.min()),
        pair_max=float(loo.max()),
        without_domain=omitted,
        equal_domain=float(np.mean(domain)),
        pairs_positive=int((y > 0).sum()),
        pairs_negative=int((y < 0).sum()),
        ties=int((y == 0).sum()),
    )


def check_stats(panel, data):
    idx, layout = direct_draws()
    n = 0
    for scope, sl in [
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ]:
        matched = panel["contrasts"][scope]
        need(set(data) == set(matched))
        for k, arr in data.items():
            record = matched[k]
            value = arr[:, :, :, sl].mean((1, 2, 3))
            lo, hi = np.percentile(value[idx].mean(1), [2.5, 97.5])
            actual = [value.mean(), lo, hi, *[value[r].mean() for r in layout.values()]]
            target = [
                record["mean"],
                *record["ci95"],
                *[record["by_domain"][d] for d in layout],
            ]
            need(np.allclose(actual, target, atol=1e-12, rtol=0))
            n += 1
    return n, layout


def paired(before, after):
    raw = (HERE / "evidence/change-10882.json").read_bytes()
    need(
        sha256(raw).hexdigest()
        == "dc64eeac1f500969652f1c659e213a7f5befd55fe3e529fa2e072f53c9a22e7f"
    )
    body = json.loads(raw)
    need(body["steps"] == list(PIN) and body["reports"] == list(PIN.values()))
    need(body["arm"] == "F2" and body["split"] == "training")
    need(
        body["implementation"]
        == sha256((HERE / "trajectory.py").read_bytes()).hexdigest()
    )
    a, x, fa = load(before, 8954)
    b, y, fb = load(after, 10882)
    need(np.array_equal(fa[:, :, 0], fb[:, :, 0]))
    summary = body["results"]
    for name in ("original", "buffered"):
        key = name + "_isolated"
        need(summary[name + "_checks"] is (a["isolation"][key] and b["isolation"][key]))
    # Every effect is linear in the per-target losses. Subtract the raw
    # measurements before constructing the effects and resampling the pairs.
    n, _ = check_stats(summary, effects(y - x))
    return dict(
        steps=body["steps"],
        verified_contrasts=n,
        paired=55,
        digest=sha256(raw).hexdigest(),
    )


def verify(directory, step=8954):
    panel, x, flags = load(directory, step)
    data = effects(x)
    n, layout = check_stats(panel, data)
    diag = panel["isolation"]
    for name, i, j in (("ordinary", 12, 1), ("buffered", 23, 2)):
        observed = np.abs(x[:, :, i] - x[:, :, 7])
        diff = observed.max(-1) > 0
        union = diff | flags[:, :, j]
        expected = dict(
            bank_mismatches=int(flags[:, :, j].sum()),
            loss_mismatches=int(diff.sum()),
            affected=int(union.sum()),
            outside_buffer=int((union & ~flags[:, :, 0]).sum()),
            max_abs=float(observed.max()),
        )
        need(expected == diag[name])
    risk = flags[:, :, 0]
    need(diag["blocks"] == risk.size and diag["risk_blocks"] == risk.sum())
    need(diag["risk_parents"] == risk.any(-1).sum() and diag["threshold"] == 2e-5)
    need(diag["original_numerical_check"] is (diag["ordinary"]["max_abs"] <= 2e-5))
    need(diag["original_isolated"] is (diag["ordinary"]["affected"] == 0))
    need(diag["buffered_isolated"] is (diag["buffered"]["affected"] == 0))
    need(diag["confined_to_boundary"] is (diag["ordinary"]["outside_buffer"] == 0))
    need(
        not diag["original_numerical_check"]
        and diag["original_isolated"] is False
        and diag["buffered_isolated"] is True
        and diag["buffered"]["affected"] == 0
        and flags[:, :, 0].sum() == 1
    )
    keep = (
        "buffered_isolated",
        "native_gain",
        "buffered_native_identity",
        "live_feedback_context",
        "buffered_live_feedback_identity",
    )
    return dict(
        source=PIN[step],
        verified_contrasts=n,
        post_hoc={k: sensitivity(data[k].mean((1, 2, 3)), layout) for k in keep},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--step", type=int, choices=tuple(PIN), default=8954)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--change-from", type=Path)
    args = p.parse_args()
    if args.change_from is not None:
        need(args.step == 10882)
        print(
            json.dumps(
                paired(args.change_from, args.private),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        raise SystemExit(0)
    print(
        json.dumps(
            verify(args.private, args.step), sort_keys=True, indent=2, allow_nan=False
        )
    )
