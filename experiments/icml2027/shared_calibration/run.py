"""Observe the unmodified shared-text analysis and check every target before aggregation."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from backoff_shared import DOMAINS, TOL, analysis, run, score
from calibrated_cache.measure import episode
from calibrated_cache.schema import GAINS
from confirmation_training.binding import bind
from shared_overlay import paired
from shared_overlay_verify import weights

from . import (AUDITS, PAIRS, PARTS, READERS, SOURCE, decision, header, parent, require)
from .table import reconcile

COLUMNS = ("base", "adaptive", "constant", "calibrated", *PARTS)
_rates = bind(paired._estimates, READERS=("single",), RULES=COLUMNS)


def replay(**paths):
    """Reuse the exact loss arrays from the earlier scorer after its output authenticates."""
    observed = []

    def evaluate(meta, tokens, native, old):
        def collect(metadata, losses, errors, counts, anchor):
            result = analysis.summarize(metadata, losses, errors, counts, anchor)
            observed.append((metadata, tokens, losses))
            return result
        return bind(analysis.evaluate, summarize=collect)(meta, tokens, native, old)

    old = parent()
    repeated = bind(run.run, evaluate=evaluate)(**paths)
    require(len(observed) == 1 and run.encode(repeated).encode() == SOURCE.read_bytes()
            and repeated == old, "original shared comparison changed")
    return (*observed[0], old)


def measure(tokens, losses, old):
    require(tokens.shape == (16, 4096) and set(losses) == set(READERS)
            and all(x.shape == (16, 5, 256) and x.dtype == np.float64 and np.isfinite(x).all()
                    and x.min() >= 0 for x in losses.values()) and PARTS == GAINS, "bad panel")
    means = {k: [] for k in READERS}
    audits = {k: [] for k in READERS}
    support = dict(four_correct=0, covered=0)
    for i, ids in enumerate(tokens):
        rows, groups = score.postings(ids)
        counts = score.activity(ids[-256:].tolist(), rows, groups)
        for field in support:
            support[field] += counts[field]
        for k in READERS:
            arr = losses[k][i]
            out = episode(ids, arr, rows, groups, diagnostic=False)
            work = out["work"]
            require(work["four_covered"] == counts["four_correct"]
                    and work["covered"] == counts["covered"], "vote mask changed")
            means[k].append([arr[0].mean(), arr[4].mean(), out["constant"].mean(),
                             out["calibrated"].mean(), *(out["gains"][p] for p in PARTS)])
            audits[k].append(out["checks"])
    require(all(v == old["work"][k] for k,v in support.items()), "different support")
    return {k: np.asarray(v) for k,v in means.items()}, audits


def summarize(meta, means, audits, old):
    sizes = np.array([m["nbytes"] for m in meta])
    groups = {d: [i for i,m in enumerate(meta) if m["domain"] == d] for d in DOMAINS}
    require(len(meta) == 16 and sizes.dtype.kind in "iu" and sizes.min() > 0
            and all(len(g) == 4 and sizes[g].sum() == paired.BYTES[d] for d,g in groups.items()),
            "changed texts or byte counts")
    indices, coeff = np.array(list(groups.values())), weights(groups, sizes)
    readers, maximum, calibrated = {}, np.zeros(10000), {}
    for k in READERS:
        x = means[k]
        require(x.shape == (16, len(COLUMNS)) and x.dtype == np.float64
                and np.isfinite(x).all() and x[:, :4].min() >= 0, "invalid loss")
        r = _rates(indices, sizes, x)["single"]
        calibrated[k] = r["calibrated"]
        gains = {p: r[a] - calibrated[k] for p,a in PAIRS.items()}
        for p, key in (("gain", "adaptive"), ("native_gain", "native")):
            parts = r[key+"_supported"] + r[key+"_unsupported"]
            require(np.abs(gains[p] - parts).max() < TOL, "contributions changed")
        gain = gains["gain"]
        direct = (x[:, 1] - x[:, 3]) * 256 @ coeff
        require(np.abs(gain[-10000:] - direct).max() < TOL, "different sampled ratios")
        maximum = np.maximum(maximum, np.abs(gain[-10000:] - gain[20]))
        audit = np.asarray(audits[k])
        require(audit.shape == (16,len(AUDITS)) and np.isfinite(audit).all(), "incomplete audit")
        readers[k] = dict(levels=paired._table({p:r[p] for p in COLUMNS[:4]}),
                          contributions=paired._table({p:r[p] for p in PARTS}),
                          audit=dict(zip(AUDITS,audit.max(0).tolist(),strict=True)),
                          **paired._table(gains))
    radius = float(np.quantile(maximum,.95))
    for item in readers.values():
        gain = item["gain"]
        gain["band95"] = [gain["mean"] - radius, gain["mean"] + radius]
    result = dict(header(old), readers=readers, radius=radius, decision=decision(readers),
                  gap=paired._describe(calibrated["F2"] - calibrated["Qwen"]))
    return reconcile(result, old)


def collect(**paths):
    meta, tokens, losses, old = replay(**paths)
    return summarize(meta, *measure(tokens, losses, old), old)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for key in ("pilot", "primary", "base-dir", "archive", "overlay"):
        parser.add_argument("--"+key, type=Path, required=True)
    print(run.encode(collect(**vars(parser.parse_args()))), end="")
