"""Compare all four readers on identical text, using the original reference archive."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from donor_65.members import require, read, sha
from shared_text import PANEL, BYTES, TARGET, texts, report
from shared_text import paired as original, reader_restart as reader, restart, compare
from window_gain import digest

from . import score

PREVIOUS = "abc6d0b0d947a2aeadf5dd4b47d177cfc79a67bb86a00963f371591c1c44f620"
REF = original.REF


def deltas(meta, first, second):
    """Every column is a signed per-token NLL difference before byte weighting."""
    require(
        len(meta) == 16
        and set(first)
        == set(second)
        == {REF, *score.ARMS, *(k + "_off" for k in score.ARMS)}
        and np.array_equal(first[REF], second[REF]),
        "reference changed",
    )
    sizes = np.asarray([v["nbytes"] for v in meta])
    groups = np.asarray([v["domain"] for v in meta])
    indices = np.stack([np.flatnonzero(groups == d) for d in BYTES])
    require(
        sizes.dtype.kind in "iu"
        and sizes.min() > 0
        and indices.shape == (4, 4)
        and sizes[indices].sum(axis=1).tolist() == list(BYTES.values()),
        "different byte totals",
    )
    raw = {}
    for arm in score.ARMS:
        for endpoint, sample in (("before", first), ("after", second)):
            raw[arm + "_copy_gain_" + endpoint] = np.subtract(
                sample[arm + "_off"], sample[arm]
            )
        raw[arm + "_gap_change"] = np.subtract(second[arm], first[arm])
        raw[arm + "_off_change"] = np.subtract(
            second[arm + "_off"], first[arm + "_off"]
        )
        raw[arm + "_copy_gain_change"] = (
            raw[arm + "_copy_gain_after"] - raw[arm + "_copy_gain_before"]
        )
        require(
            np.allclose(
                raw[arm + "_copy_gain_change"],
                raw[arm + "_off_change"] - raw[arm + "_gap_change"],
                atol=1e-12,
                rtol=0,
            ),
            "copy decomposition changed",
        )
    for family in ("F", "H"):
        for k in ("gap_change", "off_change", "copy_gain_change"):
            raw[family + "2_minus_" + family + "1_" + k] = (
                raw[family + "2_" + k] - raw[family + "1_" + k]
            )
    bits = np.stack(list(raw.values()), axis=1) * TARGET / math.log(2)
    require(
        bits.shape == (16, len(raw)) and np.isfinite(bits).all(),
        "invalid paired trajectories",
    )

    def rates(selection):
        return bits[selection].sum(-2) / sizes[selection].sum(-1)[..., None]

    domain = rates(indices)
    means = domain.mean(axis=0)
    rng = np.random.default_rng(42)
    slot = rng.integers(4, size=(10000, 4, 4))
    sampled = indices[np.arange(4)[None, :, None], slot]
    low, high = np.quantile(rates(sampled).mean(axis=1), [0.025, 0.975], axis=0)
    return {
        key: dict(
            mean=float(means[j]),
            ci95=[float(low[j]), float(high[j])],
            by_domain=dict(zip(BYTES, domain[:, j].tolist(), strict=True)),
            positive=int((bits[:, j] > 0).sum()),
            negative=int((bits[:, j] < 0).sum()),
        )
        for j, key in enumerate(raw)
    }


def verify_change(a, b, delta):
    for arm in score.ARMS:
        for endpoint, summary in (("before", a), ("after", b)):
            key = arm + "_minus_" + arm + "_off"
            truth = summary["differences"][key]
            computed = delta[arm + "_copy_gain_" + endpoint]
            require(
                abs(computed["mean"] + truth["change"]) < 1e-12
                and np.allclose(
                    computed["ci95"],
                    -np.asarray(truth["ci95"])[::-1],
                    atol=1e-12,
                    rtol=0,
                ),
                "absolute copy effect changed",
            )
        k = arm + "_minus_" + REF
        require(
            abs(
                delta[arm + "_gap_change"]["mean"]
                - (b["differences"][k]["change"] - a["differences"][k]["change"])
            )
            < 1e-12,
            "reference gap changed",
        )


def collect(archive, sample, registration, receipt):
    rows, pin = reader.recover(archive, registration, sample, None, receipt)
    aggregate = reader.summary(registration, rows)
    require(pin == receipt, "changed scores")
    for detail in (aggregate, aggregate["copy_off"]):
        compare.validate(detail)
    values = {
        k: [r[key] for _, r in rows]
        for k, key in (("", "nll"), ("_off", "head_off_nll"))
    }
    return aggregate, values


def run(pilot, primary, base, archive, receipts):
    baseline = read(original.HERE / "step-8834.json", score.EARLIER)
    old = read(original.HERE / "paired-8834.json", PREVIOUS)
    require(
        len(receipts) == 4
        and len(set(receipts)) == 4
        and old["inputs"] == score.EARLIER
        and old["step"] == baseline["step"] == 8834
        and old["panel"] == PANEL
        and old["split"] == "development",
        "unexpected original input",
    )
    sample = texts(pilot, primary, base)
    meta = [m for m, _ in sample]
    ref = baseline["reference"]
    require(
        ref["registration"]["info"]["model"] == "Qwen/" + REF
        and ref["registration"]["panel"] == PANEL
        and ref["split"] == "development",
        "wrong reference",
    )
    rows, pin = restart.collect(
        archive / "verifiedref-4b", ref["registration"], sample, None, old["reference"]
    )
    require(
        pin == old["reference"] == ref["receipt"]
        and all(ref[k] == v for k, v in report(rows).items()),
        "reference replay changed",
    )
    a, b = ({REF: [v for _, v in rows]} for _ in range(2))
    clock = {}
    for arm, current in zip(score.ARMS, receipts, strict=True):
        earlier = baseline["readers"][arm]
        ident = earlier["identity"]
        before, first = collect(
            archive / f"shared-{arm}-8834",
            sample,
            reader.registration(ident, ident["checkpoint"]),
            old["receipts"][arm],
        )
        after, second = collect(
            archive / f"shared-{arm}-9728", sample, score.registration(arm), current
        )
        require(
            before == earlier
            and before["torch"] == after["torch"]
            and before["precision"] == after["precision"] == "cpu-bf16",
            "earlier reader, arithmetic or scorer changed",
        )
        for key in ("", "_off"):
            a[arm + key] = first[key]
            b[arm + key] = second[key]
        clock[arm] = after["identity"]["checkpoint"]
    initial = original.estimate(meta, a)
    final = original.estimate(meta, b)
    require(
        all(old[k] == v for k, v in initial.items()),
        "early published intervals disagree",
    )
    change = deltas(meta, a, b)
    verify_change(initial, final, change)
    return dict(
        version="shared-development-9728-v1",
        split="development",
        panel=PANEL,
        step=score.STEP,
        positions=score.TOKENS,
        reference=pin,
        earlier=PREVIOUS,
        interruption=score.REPORT,
        receipts=dict(zip(score.ARMS, receipts, strict=True)),
        checkpoint=clock,
        precision="cpu-bf16",
        torch=str(torch.__version__),
        method_code=digest(
            [
                sha(Path(f))
                for f in (
                    __file__,
                    score.__file__,
                    score.HERE / "DESIGN.md",
                    reader.__file__,
                    original.__file__,
                    compare.__file__,
                    restart.__file__,
                    texts.__code__.co_filename,
                )
            ]
        ),
        results=final,
        paired_change=change,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "primary", "base", "archive"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--receipts", nargs=4, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
