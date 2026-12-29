"""Post hoc finite-panel ordering proof. No fitting, alternate decisions or development data."""

from collections import defaultdict
import argparse
import os
from pathlib import Path
import numpy as np
import torch

from chain_dev import mix
from chain_transfer import audit
from data import check, sha
from . import fit, gate, recheck, review


class Calibration:
    """Keep only the best eligible value per document and deduplicated feature support."""

    def __init__(self):
        self.best = {}
        self.support = defaultdict(set)
        self.seen = 0

    def record(self, features, values):
        for item, v in zip(features, values, strict=True):
            d = self.seen // 16
            self.seen += 1
            if v is None:
                continue
            self.best[d] = max(v, self.best.get(d, v))
            self.support[tuple(item)].add(d)

    def third(self):
        check(len(self.best) >= 3, "insufficient eligible documents")
        return sorted(self.best.values(), reverse=True)[2]

    def compare(self, features, values):
        check(
            len(values) > 0 and all(type(x) is int for x in values),
            "need complete correct proposals",
        )
        peak = max(values)
        higher = sum(int(y > peak) for y in self.best.values())
        tied = sum(int(y == peak) for y in self.best.values())
        bins = [0] * 4
        for x, _ in zip(features, values, strict=True):
            bins[min(3, len(self.support.get(tuple(x), ())))] += 1
        return dict(
            proposals=len(values),
            documents_strictly_higher=higher,
            documents_tied=tied,
            monotone_exclusion=higher + tied >= 3,
            feature_collision_documents=dict(
                zero=bins[0], one=bins[1], two=bins[2], three_or_more=bins[3]
            ),
        )


def inputs(items, reader, weights):
    obs = gate.observe(reader, items)
    x = audit.independent_features(mix.collect(items))
    values = recheck.score(x, obs.top.numpy(), weights)
    check(
        gate.scores(obs, weights).tolist() == [gate.FLOOR if v is None else v for v in values],
        "score disagreement",
    )
    return x.tolist(), values, obs.top.numpy()


def inspect(root, frozen, state, training, reference):
    calibration = Calibration()
    w = state["weights"]
    cutoff = state["threshold"]
    for items in fit.plain(root, fit.CAL, fit.LENGTHS):
        x, scores, _ = inputs(items, frozen, w)
        calibration.record(x, scores)
    check(
        calibration.seen == 3072 * 16
        and calibration.third() == cutoff > 0
        and sum(v > cutoff for v in calibration.best.values())
        == training["calibration"]["active_documents"],
        "positive third rank not reproduced",
    )
    out = {}
    for label, packet in (("fit", fit.FIT), ("separate", fit.OUT)):
        positives = []
        values = []
        complete = 0
        count = 0
        for rows in fit.prior.packets(root, packet):
            x, scores, top = inputs([r[0]["protected"] for r in rows], frozen, w)
            for ids, s, v, row in zip(top, scores, x, rows, strict=True):
                count += 1
                if s is None:
                    continue
                complete += 1
                y = row[1]
                ok = y >= 0
                check(bool(ok.any()) and np.all(y[~ok] == -2), "invalid padding")
                if np.array_equal(y[ok], ids[ok]):
                    positives.append(v)
                    values.append(s)
        n = (
            training["fit"]["linked_complete"]
            if label == "fit"
            else sum(a["complete"] for a in training["linked"].values())
        )
        eligible = (
            training["fit"]["positive"]
            if label == "fit"
            else reference["linked"]["eligible_correct"]
        )
        check(
            count == 16384 and complete == n and len(values) == eligible,
            "wrong correct proposal inventory",
        )
        out[label] = calibration.compare(positives, values)
    return dict(
        documents=3072, eligible_documents=len(calibration.best), positive_third=True, **out
    )


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("data", "selector", "first", "repeat", "training", "reference", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("training", "reference"):
        cli.add_argument("--" + name + "-sha256", required=True)
    args = cli.parse_args()
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not args.out.resolve().is_relative_to(args.data.resolve()),
        "private CPU check",
    )
    root = fit.source._root(args.data)
    training = review.pinned(args.training, args.training_sha256)
    ref = review.pinned(args.reference, args.reference_sha256)
    state = review.models(args.first, args.repeat, training["gate"])
    check(
        ref["training"] == args.training_sha256
        and ref["matched_counts"] is ref["matched_threshold"] is True
        and training["provenance"] == fit.identity()
        and training["split"] == ref["split"] == "training"
        and ref["review"] == fit.digest([sha(Path(recheck.__file__)), sha(Path(review.__file__))])
        and all(state[k] == training[k] for k in ("fit", "calibration")),
        "unrecognized training audit",
    )

    def version():
        return fit.digest(
            [sha(Path(__file__)), sha(Path(__file__).with_name("ORDERING.md")), ref["review"]]
        )

    pin = version()
    with torch.inference_mode():
        result = inspect(root, mix.Frozen(args.selector), state, training, ref)
    check(version() == pin and fit.identity() == training["provenance"], "code drift")
    print(
        "ordering",
        fit.exclusive(
            args.out,
            dict(
                split="training",
                post_hoc=True,
                version=pin,
                training=args.training_sha256,
                reference=args.reference_sha256,
                **result,
            ),
        ),
    )


if __name__ == "__main__":
    main()
