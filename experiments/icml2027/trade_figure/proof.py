"""Public arithmetic and provenance checks for the two frozen F2 summaries."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = {
    "train": "639d5b6db33c9e1036fcefb2d081bb0df720ee6b12576f21a5c383caef76f227",
    "packed": "20156849df4e38b0bac24b6b787c79dee2f423046760a591a7c21c4a55de2b2f",
}
PAIRS = {"train": dict(en=16, zh=7, math=16, qa=16), "packed": dict(english=10, chinese=10)}
SLOTS = ("all", "first", "later")
# Every difference is the first named loss minus the second.
EDGES = {
    "regret": ("16_one_65", "65_two_65"),
    "cache_gain": ("16_one_16", "16_one_65"),
    "advantage_vs_plain": ("65_two_none", "16_one_65"),
}
for index in ("65", "none"):
    for width in ("16", "65"):
        EDGES[f"second_{width}_{index}"] = (f"{width}_one_{index}", f"{width}_two_{index}")
    for queries in ("one", "two"):
        EDGES[f"context_{queries}_{index}"] = (f"16_{queries}_{index}", f"65_{queries}_{index}")
PATHS = {
    "context_first": ("context_two_65", "second_16_65"),
    "query_first": ("second_65_65", "context_one_65"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(x, y):
    require(math.isclose(x, y, abs_tol=1e-12, rel_tol=0), "inconsistent summary arithmetic")


def fields(x, **expected):
    for name, val in expected.items():
        require(type(x.get(name)) is type(val) and x[name] == val, f"unexpected {name}")


def verified(relative, digest):
    p = ROOT / relative
    require(p.is_file() and not p.is_symlink(), "missing public file")
    raw = p.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"unverified {relative}")
    if p.suffix == ".json":
        return json.loads(raw)


def inputs():
    return {name: verified(f"read_tradeoff/{name}-8954.json", h) for name, h in PINS.items()}


def agree(x, y):
    close(x["mean"], y["mean"])
    for domain, value in x["by_domain"].items():
        close(value, y["by_domain"][domain])
    for actual, ref in zip(x["ci95"], y["ci95"], strict=True):
        close(actual, ref)


def references(train, packed):
    """Follow both aggregate provenance chains to the same model and native baselines."""
    h = packed["binding"]
    fields(train, step=8954, arm="F2", seed=42, split="training")
    fields(
        h,
        step=8954,
        arm="F2",
        seed=42,
        split="development",
        index=train["index"],
        rule=train["analysis"],
    )
    for file, pin in (
        ("DESIGN.md", train["protocol"]),
        ("DEVELOPMENT.md", h["protocol"]),
        ("__init__.py", train["analysis"]),
        ("run.py", train["study"]),
        ("packed.py", h["scorer"]),
    ):
        verified("read_tradeoff/" + file, pin)
    require(set(h["index"]) == {"engine.py", "index.py", "oracle.py"}, "missing lexical code")
    for file, pin in h["index"].items():
        verified("suffix_cache/" + file, pin)
    verified("read_paths/measure.py", h["query"])

    profile = verified("window_gain/evidence/windows-8954.json", train["profile"])
    source = verified("source_65/evidence/step-8954.json", train["source"])
    paths = verified("read_paths/evidence/step-8954.json", train["paths"])
    model = h["model"]
    fields(profile, step=8954, seed=42, cap=65536)
    fields(profile["readers"]["F2"], checkpoint=model)
    fields(
        source["binding"],
        step=8954,
        seed=42,
        split="training",
        profile=train["profile"],
        not_before=10883,
    )
    fields(source["binding"]["checkpoints"], F2=model)
    fields(
        source["results"],
        domains={k: 2 * v for k, v in PAIRS["train"].items()},
        pairs=55,
        parents=110,
        targets=28160,
    )
    fields(
        paths["binding"],
        step=8954,
        arm="F2",
        split="training",
        seed=42,
        checkpoint=model,
        prior=train["source"],
        inputs=source["binding"]["inputs"],
        pilot=train["profile"],
        numpy=h["numpy"],
        torch=h["torch"],
    )
    sizes = paths["results"]
    fields(sizes, pairs=55, parents=110, targets=28160)
    result = train["results"]
    for w, width in (("16", "16384"), ("65", "65536")):
        for r, j in (("one", 0), ("two", 7)):
            close(result["loss"]["all"][f"{w}_{r}_none"]["mean"], sizes["losses"][width]["live"][j])
        for slot in SLOTS:
            agree(
                result["effect"][slot][f"second_{w}_none"],
                sizes["attribution"]["live_" + width][slot]["total"],
            )

    short = verified("pointer_posterior/crop/f2-8954.json", h["short"])
    long = verified("pointer_posterior/long/f2-8954.json", h["long"])
    for prior in (short, long):
        fields(prior["binding"], step=8954, seed=42, arm="F2", model=model, split="development")
        fields(
            prior, seed=42, draws=10000, domains=list(PAIRS["packed"]), suffixes=40, targets=10240
        )
    fields(short["binding"], parent=h["long"])
    fields(short, paired_units=20)
    fields(long, pairs=20)
    raw = json.dumps(short["binding"], sort_keys=True, separators=(",", ":")).encode()
    fields(h, inputs=hashlib.sha256(raw).hexdigest())
    result = packed["results"]
    for slot in SLOTS:
        agree(result["loss"][slot]["65_two_none"], long["results"]["original"][slot]["native"])
    for w in ("16", "65"):
        agree(result["loss"]["all"][w + "_two_none"], short["results"][f"loss{w}_native"])
    agree(result["effect"]["all"]["context_two_none"], short["results"]["length_native"])


def panel(report, name):
    weights = PAIRS[name]
    n = sum(weights.values())
    fields(report, pairs=n, targets=n * 2 * 256, draws=10000, primary="regret")
    audit = report["audit"]
    fields(audit, prefix_scans=n * 2 * 256 * 2, posterior_scores=n * 2 * 256 * 8)
    require(
        0 <= audit["max_abs_error"] <= 1e-10 and 0 <= audit["mixture_residual"] < 1e-9,
        "posterior check",
    )
    if name == "packed":
        fields(audit, native_terms=n * 2 * 256 * 2, legacy_exact=True)
        require(0 <= audit["native_max_abs"] <= 1e-10, "native check")
    losses = {
        f"{w}_{r}_{c}" for w in ("16", "65") for r in ("one", "two") for c in ("16", "65", "none")
    }
    tables = report["results"]
    require(set(tables) == {"loss", "effect"}, "unexpected tables")
    for kind, keys in (("loss", losses), ("effect", set(EDGES))):
        slots = tables[kind]
        require(set(slots) == set(SLOTS), "slot roster")
        for slot, rows in slots.items():
            require(set(rows) == keys, "cell roster")
            for cell in rows.values():
                require(
                    set(cell) == {"mean", "by_domain", "ci95"}
                    and cell["by_domain"].keys() == weights.keys(),
                    "domain roster",
                )
                lo, hi = cell["ci95"]
                require(
                    all(
                        type(v) is float and math.isfinite(v)
                        for v in (lo, hi, cell["mean"], *cell["by_domain"].values())
                    )
                    and lo <= cell["mean"] <= hi,
                    "malformed interval",
                )
                if kind == "loss":
                    require(min(lo, *cell["by_domain"].values()) >= 0, "negative loss")
                close(
                    cell["mean"],
                    math.fsum(weights[k] * v for k, v in cell["by_domain"].items()) / n,
                )
    # All summaries use the same target slots and all four cells for either order.
    for domain in (None, *weights):

        def value(kind, slot, key):
            row = tables[kind][slot][key]
            return row["mean"] if domain is None else row["by_domain"][domain]

        for kind in tables:
            for key in tables[kind]["all"]:
                close(
                    value(kind, "all", key),
                    (value(kind, "first", key) + 31 * value(kind, "later", key)) / 32,
                )
        for slot in SLOTS:
            for key, (positive, negative) in EDGES.items():
                close(
                    value("effect", slot, key),
                    value("loss", slot, positive) - value("loss", slot, negative),
                )
            for edges in PATHS.values():
                close(
                    value("effect", slot, "regret"),
                    math.fsum(value("effect", slot, k) for k in edges),
                )


def verify(reports):
    require(reports.keys() == PAIRS.keys(), "panel roster")
    for name, report in reports.items():
        panel(report, name)
    references(reports["train"], reports["packed"])


if __name__ == "__main__":
    verify(inputs())
    print("Two reports verified across 72 loss summaries and 66 paired contrasts.")
