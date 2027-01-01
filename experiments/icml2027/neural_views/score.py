"""Evaluate fixed P2 readouts with no preprocessing fitted on transfer cases."""
from hashlib import sha256
from pathlib import Path
from math import log
import numpy as np

from frozen_pairs import SPLITS
from frozen_transfer import NAMESPACES, VIEWS
from neural_pairs import HEADS, RAW, White, Head, digest, need
from neural_pairs.__main__ import compare, predict, panel
from neural_pairs.table import CAPTURE, read as reference

PLAN = "b710ae0fb57943dd0312ee355f7b1728f7e189f5ec2e8e055dcf27b9834da438"
PARENT = "12d0e39e799c339aa1256ed103c56eae3d3c3713eb076cd5c4d1136246fcd369"
PAIR = {"offset": ("split", "common"), "names": ("unseen", "fresh"),
        "noise": ("distractors", "fresh")}
HERE = Path(__file__).resolve().parent


def fits(training, report):
    """One fit per head on the same training data. Recheck every learned coefficient."""
    sl = SPLITS["fit"]
    targets = training["labels"][sl].astype(np.int64) + 90
    maps = {k: White.fit(training[k][sl]) for k in ("raw", "pooled")}
    checked = {k: digest(w.mean, w.transform) for k, w in maps.items()}
    need(checked == report["whitening"], "changed whitening map")
    heads = {}
    for name in HEADS:
        source = "raw" if name in RAW else "pooled"
        h = Head.fit(name, maps[source], training[source][sl], targets)
        need(h.fingerprint() == report["fits"][name]["digest"], "changed readout")
        heads[name] = h
    return heads


def indices(a, b):
    # Only the outer dimensions of the stored capture enter selection.
    return np.arange(1920).reshape(2, 12, 5, 4, 4)[a, :, b].reshape(-1)


def view(heads, data, idx, draws):
    scores, groups = {}, {}
    for name, h in heads.items():
        src = "raw" if name in RAW else "pooled"
        z = predict(h, data[src][idx])
        s, v = [], []
        # Targets never enter prediction.
        panel(s, v, z, data["labels"][idx].astype(np.int64) + 90, True)
        scores[name] = s[0]
        groups[name] = v[0]
    contrasts = {k: compare(u - groups["aligned"], draws)
                 for k, u in groups.items() if k != "aligned"}
    return dict(scores=scores, minus_aligned=contrasts), groups["aligned"]


def decision(stats, across):
    signals = {k: dict(majority=v["scores"]["aligned"]["correct"] > 96,
                       below_log_two=v["scores"]["aligned"]["nll"] < log(2))
               for k, v in stats.items()}
    return dict(offset_sensitive=across["offset"]["ci95"][0] > 0, signals=signals)


def measure(training, transfer, capture):
    need(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == PLAN,
         "changed transfer plan")
    source = reference(HERE.parent / "neural_pairs/result.json", PARENT)
    heads = fits(training, source)
    draws = np.random.Generator(np.random.PCG64(42)).integers(0, 12, size=(10000, 12))
    out = {}
    for a, name in enumerate(NAMESPACES):
        stats, per_layout = {}, {}
        for b, condition in enumerate(VIEWS):
            stats[condition], per_layout[condition] = view(heads, transfer, indices(a, b), draws)
        delta = {k: compare(per_layout[v] - per_layout[t], draws) for k, (v, t) in PAIR.items()}
        out[name] = dict(panels=stats, aligned_changes=delta, checks=decision(stats, delta))
    hashes = {k: h.fingerprint() for k, h in heads.items()}
    need(hashes == {k: v["digest"] for k, v in source["fits"].items()},
         "parameters changed during transfer")
    return dict(version=1, capture=capture, training=CAPTURE, parent=PARENT, plan=PLAN,
                primary=["replica", "offset"], rows=1920, fitting_rows=768, heads=hashes,
                seed=42, generated=True, training_credit=0, checks=dict(singletons=15360,
                permutations=80), namespaces=out)
