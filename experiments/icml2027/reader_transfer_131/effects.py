"""Matched contrasts for four previously trained readers. No model selection."""

from functools import lru_cache
import numpy as np

ARMS = ("F1", "F2", "H1", "H2")
CELLS = (36, 2, 3, 2, 2, 256)
EPS = 1e-12
FIELDS = ("short", "intact", "exchange", "length", "identity")
AUTO = ("intact", "length", "identity")
GROUPS = ("flat", "hierarchy", "hierarchy_minus_flat")


def check(test, why):
    if not test:
        raise ValueError(why)


@lru_cache(maxsize=1)
def weights():
    g = np.random.default_rng(42)
    blocks = []
    for n in (3, 33):
        ids = g.integers(n, size=(10000, n))
        freq = np.zeros((10000, n), np.float64)
        np.add.at(freq, (np.arange(10000)[:, None], ids), 1.0)
        blocks.append(freq / n * (n / 36))
    w = np.concatenate(blocks, 1)
    check(np.allclose(w.sum(1), 1, rtol=0, atol=1e-15), "stratum weights")
    w.setflags(write=False)
    return w


def quant(values):
    """Each row is an effect in one recipient and one target, paired before resampling."""
    check(
        values.shape == (36, 2, 256) and np.isfinite(values).all(), "wrong score panel"
    )
    reshaped = values.reshape(36, 2, 8, 32)
    return np.stack(
        (
            reshaped.mean((1, 2, 3)),
            reshaped[:, :, :, 0].mean((1, 2)),
            reshaped[:, :, :, 1:].mean((1, 2, 3)),
        ),
        axis=1,
    )


def features(a):
    short, original, exchanged = np.moveaxis(a, 2, 0)
    return np.stack(
        (short, original, exchanged, short - original, exchanged - original), axis=0
    )


def readout(raw):
    """Return pair means for each reader, family and order contrast."""
    check(set(raw) == set(ARMS), "missing reader")
    scores = {}
    for name in ARMS:
        x = raw[name]
        check(
            type(x) is np.ndarray
            and x.dtype == np.float32
            and x.shape == CELLS
            and (x >= 0).all()
            and np.isfinite(x).all(),
            "incomplete raw input",
        )
        if name.endswith("1"):
            check(
                x[:, :, :, 0].tobytes() == x[:, :, :, 1].tobytes(),
                "one-read intervention drift",
            )
        scores[name] = features(x.astype(np.float64))
    result = {}
    for mode, idx in (("live", 0), ("off", 1)):
        for name in ARMS:
            for i, k in enumerate(FIELDS):
                result[mode, name, "native", k] = quant(scores[name][i, :, :, 0, idx])
        signed = {}
        for pair, a, b in (("flat", "F1", "F2"), ("hierarchy", "H1", "H2")):
            left = scores[a][:, :, :, 0, idx]
            right = scores[b][:, :, :, 0, idx]
            one = scores[b][:, :, :, 1, idx]
            # NLL differences use cost(old)-cost(new). Gain differences use new-old.
            signs = np.asarray([1, 1, 1, -1, -1], dtype=np.float64).reshape(5, 1, 1, 1)
            terms = {
                "trained": signs * (left - right),
                "shared_one": signs * (left - one),
                "inference": signs * (one - right),
            }
            check(
                np.allclose(
                    terms["trained"],
                    terms["shared_one"] + terms["inference"],
                    atol=EPS,
                    rtol=0,
                ),
                "attribution failed",
            )
            for what, array in terms.items():
                for i, k in enumerate(FIELDS):
                    result[mode, pair, what, k] = quant(array[i])
            signed[pair] = terms
        for what, arr in signed["hierarchy"].items():
            for i, k in enumerate(FIELDS):
                result[mode, GROUPS[-1], what, k] = quant(
                    arr[i] - signed["flat"][what][i]
                )
    return result


def summarize(row):
    """Three region summaries. The same pair weights enter every interval."""
    keys = list(row)
    all_scores = np.stack([row[k] for k in keys], axis=2)
    check(
        all_scores.shape == (36, 3, len(keys))
        and np.isfinite(all_scores).all()
        and np.allclose(
            all_scores[:, 0],
            (all_scores[:, 1] + 31 * all_scores[:, 2]) / 32,
            rtol=0,
            atol=EPS,
        ),
        "inconsistent slot breakdown",
    )
    result = {}
    for j, region in enumerate(("all", "first", "later")):
        sub = all_scores[:, j, :]
        lo, hi = np.quantile(weights() @ sub, [0.025, 0.975], axis=0)
        result[region] = {}
        for t, key in enumerate(keys):
            x = sub[:, t]
            result[region][".".join(key)] = dict(
                mean=float(x.mean()),
                ci95=[float(lo[t]), float(hi[t])],
                by_domain=dict(en=float(x[:3].mean()), math=float(x[3:].mean())),
                positive=int((x > EPS).sum()),
                negative=int((x < -EPS).sum()),
                ties=int((np.abs(x) <= EPS).sum()),
            )
    return result


def criteria(values):
    d = values["all"]
    out = {}
    for pair, arm in (("flat", "F2"), ("hierarchy", "H2")):
        keys = [f"live.{pair}.trained.{m}" for m in AUTO] + [
            f"live.{arm}.native.{m}" for m in ("length", "identity")
        ]
        out[pair] = {k: d[k]["ci95"][0] > 0 for k in keys}
        out[pair]["all_five"] = all(out[pair].values())
    return out


def paired(first, second):
    """No release or confirmation verdict. Contrasts condition on the same seed and history set."""
    check(first.keys() == second.keys(), "different endpoint keys")
    later = summarize(second)
    return dict(
        first=summarize(first),
        primary=later,
        change=summarize({k: second[k] - v for k, v in first.items()}),
        exploratory_criteria=criteria(later),
        eligible_for_selection=False,
    )
