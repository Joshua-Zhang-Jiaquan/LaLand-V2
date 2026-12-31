"""Changes over two authorized development archives. No new model evaluations."""

from pathlib import Path
import numpy as np

from copy_state import development as early
from copy_state.controls import predict
from donor_65.members import read, require, sha
import stable_transfer as late
from window_gain import digest, fractions, summary

HERE = Path(__file__).parent
EARLY = "f89485c6fe02065a89eb19f9e91ce33be737ff617fbc706c948e19737e8b1aa5"
DECISION = "89c6dce8ea1392057f4ab52c6b0d72e3bc2fe9ececb18d8c837ba7cff6643655"


def check_panel(a, b):
    e, t = a["binding"], b["binding"]
    require(
        a["documents"] == b["documents"] == 236
        and a["targets"] == b["targets"] == 60416
        and e["ordered_inputs"] == t["ordered_inputs"]
        and e["split"] == t["split"] == "development"
        and t["decision"] == DECISION
        and e["training"] == t["early_fit"] == early.REPORT
        and e["verification"] == t["early_audit"] == early.VERIFY
        and e["numpy"] == t["numpy"] == str(np.__version__)
        and a["receipt"] != b["receipt"],
        "different development data",
    )
    x, y = e["parent"], t["parent"]
    require(
        all(
            x[k] == y[k]
            for k in ("code", "panel", "precision", "registration", "torch", "version")
        )
        and [x["identity"]["step"], y["identity"]["step"]] == [2048, 8834]
        and all(
            w["identity"]["seed"] == 42
            and w["identity"]["cycle"] == 4
            and w["identity"]["arm"] == "F2"
            for w in (x, y)
        ),
        "unmatched checkpoint methods",
    )


def scores(folder, report, decoder):
    records, chain = early.parent.snapshot(folder, report["receipt"], True)
    require(
        records[0] == report["binding"] and chain.hexdigest() == report["receipt"],
        "receipt or binding mismatch",
    )
    data, proof = decoder(records[1:])
    require(proof == report["numerical"], "numerical replay changed")
    return data


def means(data, coefficients):
    result = {}
    for length in early.WIDTHS:
        variants = predict(data[length], coefficients)
        result[length] = {}
        for name in ("A", "C", "D"):
            v = variants[name]
            require(
                v.shape == (236, 8, 32) and np.isfinite(v).all(), "invalid predictions"
            )
            result[length][name] = v.mean((1, 2)).reshape(4, 59)
    return result


def differences(base, frozen, refit):
    levels = {}
    for length in early.WIDTHS:
        a, b, c = (x[length] for x in (base, frozen, refit))
        require(np.array_equal(b["A"], c["A"]), "base model changed with coefficients")
        row = dict(original_drop=a["A"] - b["A"])
        for name, target in (("static", "C"), ("original", "A")):
            gains = [x[target] - x["D"] for x in (a, b, c)]
            e, old, new = gains
            terms = dict(
                early=e,
                frozen=old,
                refit=new,
                frozen_change=old - e,
                separate_change=new - e,
                refit_effect=new - old,
            )
            require(
                np.allclose(
                    terms["separate_change"],
                    terms["frozen_change"] + terms["refit_effect"],
                    rtol=0,
                    atol=1e-12,
                ),
                "incorrect refit decomposition",
            )
            row.update({name + "_" + key: v for key, v in terms.items()})
        levels[length] = row
    levels["16K_minus_4K"] = {k: levels["16K"][k] - v for k, v in levels["4K"].items()}
    return levels


def intervals(values):
    rng = np.random.default_rng(42)
    weights = [fractions(early.N, rng) for _ in early.DOMAINS]
    results = {}
    for length, cols in values.items():
        x = np.stack(list(cols.values()), axis=-1)
        require(
            x.shape == (4, 59, len(cols)) and np.isfinite(x).all(),
            "invalid paired layout",
        )
        draws = sum(w @ v for w, v in zip(weights, x, strict=True)) / 4
        results[length] = {
            k: summary(x[:, :, j], draws[:, j], early.DOMAINS)
            for j, k in enumerate(cols)
        }
    return results


def match(a, b):
    for k in ("mean", "ci95"):
        require(np.allclose(a[k], b[k], rtol=0, atol=1e-12), "published effect changed")


def run(first, second, report, expected):
    a = read(early.HERE / "evidence/development-2048.json", EARLY)
    b = read(report, expected)
    check_panel(a, b)
    registration, (refit, original) = late.authorize(DECISION)
    require(registration == b["binding"]["training"], "late fitting decision changed")
    early_rows = scores(first, a, early.packet)
    late_rows = scores(second, b, late.packet)
    values = differences(
        means(early_rows, original), means(late_rows, original), means(late_rows, refit)
    )
    out = intervals(values)
    for length, cols in out.items():
        for name, key in (("original", "A_minus_D"), ("static", "C_minus_D")):
            match(cols[name + "_early"], a["results"]["effects"][length]["all"][key])
            match(cols[name + "_refit"], b["results"]["effects"][length]["all"][key])
        if length in early.WIDTHS:
            match(
                cols["static_frozen"],
                b["results"]["earlier_coefficients"][length]["early_C_minus_early_D"],
            )
    return dict(
        version="local-copy-change-v1",
        split="development",
        seed=42,
        draws=10000,
        parents=236,
        targets=60416,
        steps=[2048, 8834],
        reports=[EARLY, expected],
        ordered=a["binding"]["ordered_inputs"],
        implementation=digest(
            [
                sha(Path(p))
                for p in (
                    __file__,
                    HERE / "DESIGN.md",
                    early.__file__,
                    late.__file__,
                    predict.__code__.co_filename,
                    fractions.__code__.co_filename,
                )
            ]
        ),
        effects=out,
    )
