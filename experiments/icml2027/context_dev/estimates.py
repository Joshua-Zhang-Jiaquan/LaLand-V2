"""Shared paired document bootstrap within each registered domain or language."""

import math
import numpy as np

from data import check
from evaluation.long_context import digest, is_hash
from . import depth, score

DRAWS = 10000
SEED = 2027


def _loss(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _validate_language(row, model):
    check(
        set(row)
        == {"id", "domain", "source", "suffix", "local", "shuffled", "bytes", "tokens", "scores"}
        and all(is_hash(row[k]) for k in ("source", "suffix", "local", "shuffled"))
        and row["shuffled"] != row["source"]
        and type(row["bytes"]) is int
        and row["bytes"] > 0
        and row["tokens"] == 256
        and set(row["scores"]) == set(score.MODES),
        "invalid suffix commitments",
    )
    fields = {"nll", "first", "accuracy"}
    if model["decoder"] == "diffusion":
        fields.add("masked")
    for point in row["scores"].values():
        check(
            set(point) == fields
            and all(_loss(point[k]) for k in fields - {"accuracy"})
            and 0 <= point["accuracy"] <= 1,
            "invalid language observation",
        )


def _validate_probe(row, docs):
    p = 128 * int((0.5 + row["id"] % 10) / 10 * 125)
    check(
        set(row)
        == {"domain", "id", "source", "prompt", "target", "position", "gap", "remote", "scores"}
        and row["source"] == docs[row["domain"], row["id"]]
        and all(is_hash(row[k]) for k in ("prompt", "target"))
        and row["position"] == p
        and row["gap"] == 16384 - 52 - p
        and row["remote"] is (p + 12 <= 12288)
        and set(row["scores"]) == set(score.PAIRS),
        "invalid controlled prompt",
    )
    for point in row["scores"].values():
        check(
            set(point) == {"first_nll", "answer_nll", "exact", "first"}
            and all(_loss(point[k]) for k in ("first_nll", "answer_nll"))
            and all(type(point[k]) is int and point[k] in (0, 1) for k in ("exact", "first")),
            "invalid controlled observation",
        )


def _rows(parts, key, model):
    records = {}
    docs = {}
    pins = {}
    for task, domains, count in (
        ("language", score.DOMAINS, 64),
        ("evidence", score.DOMAINS[:2], 20),
    ):
        ordered = []
        for part in parts:
            for r in part["modes"][key][task]:
                i = r["id"]
                check(
                    type(i) is int
                    and (i // 2 if task == "language" else i) % len(parts) == part["rank"],
                    "wrong shard",
                )
                if task == "language":
                    _validate_language(r, model)
                    docs[r["domain"], i] = r["source"]
                else:
                    _validate_probe(r, docs)
                ordered.append(r)
        ordered.sort(key=lambda r: (score.DOMAINS.index(r["domain"]), r["id"]))
        check(
            [(r["domain"], r["id"]) for r in ordered]
            == [(d, j) for d in domains for j in range(count)],
            "incomplete or duplicated development panel",
        )
        records[task] = ordered
        pins[task] = digest([{k: v for k, v in r.items() if k != "scores"} for r in ordered])
    return records, digest(pins)


def collect(parts):
    check(
        1 <= len(parts) <= 8 and sorted(p["rank"] for p in parts) == list(range(len(parts))),
        "wrong rank set",
    )
    base = parts[0]
    enabled = base["extrapolate"]
    model = base["model"]
    check(
        type(enabled) is bool
        and model.keys()
        == {"config", "family", "decoder", "refinement", "tied", "rounds", "location", "copy_dim"}
        and model["decoder"] in ("ar", "diffusion")
        and type(model["rounds"]) is int
        and model["rounds"] in (1, 2, 4)
        and model["copy_dim"] in (0, 64)
        and (
            (
                model["family"] in ("dense", "window", "linear", "sparse", "hybrid")
                and model["decoder"] == "ar"
                and model["copy_dim"] == 0
                and model["rounds"] == 1
                and model["location"] is None
                and model["tied"] is None
                and model["refinement"] == "none"
            )
            or (
                model["family"] is None
                and model["refinement"] in ("none", "deterministic", "diffusion")
                and model["location"] in ("local", "persistent")
                and type(model["tied"]) is bool
            )
        )
        and is_hash(model["config"])
        and is_hash(base["checkpoint"]),
        "invalid context checkpoint",
    )
    if enabled:
        check(
            model["family"] is None
            and model["refinement"] in ("deterministic", "diffusion")
            and model["rounds"] in (1, 2, 4)
            and model["tied"] is True
            and model["location"] in ("local", "persistent"),
            "incompatible extrapolation",
        )
    expected = dict(
        version=score.VERSION,
        split="development",
        panel=score.PANEL_PIN,
        tokenizer=score.TOKENIZER_PIN,
        source=score.source_id(),
        checkpoint=base["checkpoint"],
        model=model,
        world=len(parts),
        extrapolate=enabled,
    )
    keys = ("native", "diagnostic_r8") if enabled else ("native",)
    for p in parts:
        check(
            set(p) == set(expected) | {"rank", "checks", "modes"}
            and all(p[k] == v for k, v in expected.items())
            and set(p["modes"]) == set(keys)
            and all(set(v) == {"language", "evidence"} for v in p["modes"].values()),
            "changed context experiment",
        )
        depth.validate(p["checks"], enabled)
    if enabled:
        check(len({p["checks"]["before"]["state"] for p in parts}) == 1, "different rank weights")
    raw = {}
    identities = set()
    for key in keys:
        rows, pin = _rows(parts, key, model)
        identities.add(pin)
        raw[key] = rows
    check(len(identities) == 1, "changed samples across inference depths")
    expected.update(
        panel_records=identities.pop(),
        mutation_check=enabled,
        guard_receipt=(
            digest([p["checks"] for p in sorted(parts, key=lambda p: p["rank"])])
            if enabled
            else None
        ),
    )
    return expected, raw


def _natural(row):
    y = row["scores"]
    values = {
        f"{m}_{metric if metric != 'first' else 'first_nll'}": y[m][metric]
        for m in score.MODES
        for metric in ("nll", "first", "accuracy")
    }
    for m in score.MODES:
        if "masked" in y[m]:
            values[m + "_masked_ce"] = y[m]["masked"]
    return dict(
        **values,
        short_minus_full_nll=y["short"]["nll"] - y["full"]["nll"],
        shuffled_minus_full_nll=y["shuffled"]["nll"] - y["full"]["nll"],
    )


def _controlled(row):
    y = row["scores"]
    a, b = y["intact"], y["removed"]
    values = {
        f"{m}_{k}": y[m][k]
        for m in score.PAIRS
        for k in ("answer_nll", "first_nll", "first", "exact")
    }
    return dict(
        **values,
        net_exact=a["exact"] - b["exact"],
        net_first=a["first"] - b["first"],
        removed_minus_intact_answer_nll=b["answer_nll"] - a["answer_nll"],
        removed_minus_intact_first_nll=b["first_nll"] - a["first_nll"],
    )


def _contrast(left, right):
    check(left.keys() == right.keys(), "unequal evaluation metrics")
    out = {}
    for k in left:
        # Positive losses saved and accuracy gains favor the left arm.
        if "_minus_" in k or k.startswith("net_"):
            out[k + "_difference"] = left[k] - right[k]
        elif k.endswith(("_nll", "_masked_ce")):
            out[k + "_decrease"] = right[k] - left[k]
        else:
            out[k + "_gain"] = left[k] - right[k]
    return out


def _intervals(values, columns, docs, language):
    def estimate(series):
        return dict(
            estimate=float(series[0]), ci95=np.quantile(series[1:], [0.025, 0.975]).tolist()
        )

    result = dict(documents=docs)
    points = {k: v for k, v in zip(columns, values.T, strict=True)}
    if language:
        bytes_per_token = points.pop("_bytes_per_token")
        for m in score.MODES:
            nll = points[m + "_nll"]
            points[m + "_causal_perplexity"] = np.exp(nll)
            points[m + "_bits_per_byte"] = nll / (math.log(2) * bytes_per_token)
    check(all(np.isfinite(x).all() for x in points.values()), "nonfinite estimate")
    result["metrics"] = {k: estimate(v) for k, v in points.items()}
    return result


def _summarize(rows, other=None, *, language=False):
    rng = np.random.default_rng(SEED)
    fn = _natural if language else _controlled
    values = [fn(r) for r in rows]
    if other is not None:
        for i, r in enumerate(other):
            base = values[i]
            control = fn(r)
            common = sorted(base.keys() & control.keys())
            values[i] = _contrast({k: base[k] for k in common}, {k: control[k] for k in common})
    elif language:
        for v, r in zip(values, rows, strict=True):
            v["_bytes_per_token"] = r["bytes"] / r["tokens"]
    columns = sorted(values[0])
    check(all(sorted(v) == columns for v in values), "mixed outcomes")
    matrix = np.array([[v[k] for k in columns] for v in values], dtype=np.float64)
    groups = score.DOMAINS if language else score.DOMAINS[:2]
    totals = []
    by_domain = {}
    for d in groups:
        x = matrix[[i for i, r in enumerate(rows) if r["domain"] == d]]
        check(len(x) * len(groups) == len(rows), "unbalanced domain")
        samples = np.empty((DRAWS + 1, len(columns)))
        samples[0] = x.mean(0)
        for start in range(1, DRAWS + 1, 256):
            stop = min(DRAWS + 1, start + 256)
            ids = rng.integers(0, len(x), (stop - start, len(x)))
            samples[start:stop] = x[ids].mean(1)
        totals.append(samples)
        by_domain[d] = _intervals(samples, columns, len(x), language and other is None)
    return dict(
        domains=by_domain,
        overall=_intervals(np.mean(totals, 0), columns, len(rows), language and other is None),
    )


def summarize(left, right=None):
    def subset(records, remote):
        if records is None:
            return None
        return [row for row in records["evidence"] if remote is None or row["remote"] is remote]

    return dict(
        natural=_summarize(left["language"], right["language"] if right else None, language=True),
        controlled={
            k: _summarize(subset(left, remote), subset(right, remote))
            for k, remote in (("all", None), ("remote", True), ("local", False))
        },
    )


def aggregate(parts):
    header, modes = collect(parts)
    report = dict(**header, draws=DRAWS, bootstrap_seed=SEED, native=summarize(modes["native"]))
    if header["extrapolate"]:
        report.update(
            diagnostic_r8=summarize(modes["diagnostic_r8"]),
            diagnostic_r8_vs_native=summarize(modes["diagnostic_r8"], modes["native"]),
        )
    return report


def compare(left, right):
    """Compare two checkpoints using their deployed depths only."""
    a, x = collect(left)
    b, y = collect(right)
    check(
        a["panel_records"] == b["panel_records"] and a["checkpoint"] != b["checkpoint"],
        "unpaired checkpoint comparison",
    )
    return dict(
        left=a["checkpoint"],
        right=b["checkpoint"],
        split="development",
        depth="native",
        draws=DRAWS,
        bootstrap_seed=SEED,
        **summarize(x["native"], y["native"]),
    )
