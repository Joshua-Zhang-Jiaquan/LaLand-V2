"""Offline standard-library replay for the prepared span and query comparison."""

from pathlib import Path
import math

from restart_audit import check, digest, file_hash, read
from .stats import summarize

HERE = Path(__file__).resolve().parent
DESIGN = "ddda4a6e9cb7006a05c931dfdfe423029dbef75d38f8d56682b5065f25bc0573"
PARENT = "10a56e32c12873bd3352c410c939f0e6f488f5bf7c8a413ef9a3121b471c0a86"
DENSE = "58c3dead749e14e84f32ff9cf9de6101aee6edcbcf06fb507a354bae12c6cf93"
CHECKPOINT = "ba1eb7542e93fc1c733c9361c4ef60c10152446636797337b5f8be1c76b33115"
INPUTS = dict(
    repeat="005b9a81009c731b934b0861159b6f7db84669973232cf6eb8e71dcb78fa7bbb",
    clean="bd360fa79e4908f3d6fb9a33c9c16da10afcec94c7e0afa2849914c40d255414",
)
PREFIX = 130816
CONFIG = {"A": (65280, 1), "B": (65280, 2), "C": (PREFIX, 1), "D": (PREFIX, 2)}
OPS = ("qkv", "out", "gate_up", "down")
HEADER = dict(
    version="aligned-span-v1",
    step=11394,
    seed=42,
    device="cpu",
    precision="BF16",
    threads=1,
    batch=1,
    split="generated",
    design=DESIGN,
    parent=PARENT,
    dense_parent=DENSE,
    inputs=INPUTS,
    checkpoint=CHECKPOINT,
)


def files():
    names = (
        "aligned_span/__init__.py aligned_span/run.py aligned_span/stats.py "
        "aligned_time/__init__.py aligned_time/session.py prepared_time/trial.py "
        "prepared_time/run.py prepared_inference/replica.py restart_audit/__init__.py "
        "reader_cost/verify.py incremental_time/run.py "
        "prepared_inference/audit.py prepared_incremental/__init__.py "
        "read_time_131/__init__.py read_time_131/run.py reader_cost/__init__.py "
        "fixed_attention/__init__.py read_incremental/__init__.py incremental_ar/reader.py "
        "incremental_time/audit.py confirmation_training/binding.py "
        "dual_greedy/__init__.py dual_greedy/f2.py suffix_cache/index.py "
        "suffix_cache/engine.py suffix_cache/oracle.py "
        "cycle_four/model.py cycle_four/reader.py cycle_three/model.py cycle_three/alignment.py "
        "cycle_two/model.py cycle_two/reader.py iterative/local.py iterative/reader.py "
        "controls/attention.py ../hl-block200/model.py distant_sums/reader.py"
    ).split()
    names.extend("architecture/" + p.name for p in sorted((HERE.parent / "architecture").glob("*.py")))
    return {name: file_hash(HERE.parent / name) for name in names}


def baseline():
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "changed protocol")
    prior = read(HERE.parent / "read_time_131/trained-11394.json", PARENT)
    previous = read(HERE.parent / "prepared_time/trained-11394.json", DENSE)
    check(
        prior["fixture"] == INPUTS["repeat"]
        and previous["inputs"] == INPUTS
        and prior["checkpoint"] == previous["checkpoint"] == CHECKPOINT,
        "different comparator",
    )
    dense = {name: group["AC"] for name, group in previous["audit"].items()}
    return prior["observed"], dense, dense["repeat"]["counts"]["C"]["layout"]


def fingerprint(value):
    return type(value) is str and len(value) == 64 and not set(value) - set("0123456789abcdef")


def work(key, cached):
    width, n = CONFIG[key]
    return dict(
        neural_prefix=width,
        lexical_prefix=PREFIX,
        queries_per_block=n,
        layers=28,
        blocks=2,
        commits=2,
        accepted=64,
        body_positions_per_layer=64 if cached else 2048,
        pointer_positions=2048,
        vocab_positions=64,
        block_kv_bytes=0,
        block_kv_peak_bytes=2 * 28 * 2 * 79 * 64 * 2 if cached else 0,
    )


def timeline(width, prefix):
    # Absolute and neural cursors immediately before and after each acceptance.
    return digest([[prefix + i, width + i, prefix + i + 1, width + i + 1] for i in range(64)])


def _casts(values):
    check(
        set(values) == {"table_casts", "weight_cast_values", "other_cast_values"}
        and all(type(x) is int and x >= 0 for x in values.values()),
        "invalid cast counts",
    )


def _inspect(row, key, label, cached, layout):
    check(
        set(row)
        == {"result", "trace", "timeline", "commits", "projections", "setup", "forward", "scratch"},
        "invalid audit fields",
    )
    width, n = CONFIG[key]
    result = row["result"]
    w = work(key, cached)
    check(
        set(result) == {"observed", "work", "layout"}
        and digest(result["work"]) == digest(w)
        and digest(result["layout"]) == digest(layout if cached else None)
        and digest(row["projections"]) == digest(dict.fromkeys(OPS, w["body_positions_per_layer"]))
        and digest(row["scratch"]) == digest([w["block_kv_peak_bytes"]] * 2),
        "work or storage mismatch",
    )
    observed = result["observed"]
    loss = observed["posterior_nll"]
    check(
        type(loss) is float
        and 0 <= loss < math.inf
        and fingerprint(observed["signature"])
        and digest(observed)
        == digest(
            dict(
                signature=observed["signature"],
                posterior_nll=loss,
                accepted=64,
                active=64 if label == "repeat" else 0,
                prefix=width,
                lexical=PREFIX,
                prefill_queries=0,
                decode_queries=2 * n,
            )
        ),
        "invalid prediction record",
    )
    check(
        fingerprint(row["trace"])
        and row["timeline"] == timeline(width, PREFIX)
        and type(row["commits"]) is list
        and len(row["commits"]) == 2
        and all(fingerprint(h) for h in row["commits"])
        and len(set(row["commits"])) == 2,
        "missing dense trace or commit",
    )
    f = row["forward"]
    _casts(f)
    check(f["other_cast_values"] > 0, "missing activation conversions")
    if cached:
        setup = row["setup"]
        _casts(setup)
        check(
            setup
            == dict(
                weight_cast_values=layout["prepared_bf16_values"], table_casts=1, other_cast_values=0
            )
            and f["weight_cast_values"] == f["table_casts"] == 0,
            "incorrect prepared casts",
        )
    else:
        check(
            row["setup"] is None
            and f["table_casts"] == 64
            and f["weight_cast_values"] > 64 * 248070 * 256,
            "incorrect original casts",
        )


def validate_audit(audit, reference, dense, layout):
    check(set(audit) == set(INPUTS), "missing fixture")
    expected = {}
    for label, group in audit.items():
        check(set(group) == set(CONFIG), "missing path")
        for key, pair in group.items():
            check(set(pair) == {"native", "prepared"}, "missing comparator")
            a, b = pair["native"], pair["prepared"]
            _inspect(a, key, label, False, layout)
            _inspect(b, key, label, True, layout)
            obs = a["result"]["observed"]
            check(
                obs == b["result"]["observed"]
                and all(a[name] == b[name] for name in ("trace", "timeline", "commits")),
                "dense or commit mismatch",
            )
            if label == "repeat":
                check(obs == reference[key], "historical decisions changed")
                expected[key] = b["result"]
            if key == "D":
                check(
                    obs == dense[label]["common"]["observed"]
                    and a["trace"] == dense[label]["traces"]["A"],
                    "pinned full decoder changed",
                )
    return expected


def verify(data):
    reference, dense, layout = baseline()
    check(
        set(data) == set(HEADER) | {"files", "runtime", "audit", "trials", "report"}
        and digest({k: data[k] for k in HEADER}) == digest(HEADER)
        and data["files"] == files(),
        "wrong experiment or implementation",
    )
    env = data["runtime"]
    check(
        set(env) == {"python", "numpy", "torch", "cpu_capability"}
        and all(type(v) is str and v for v in env.values()),
        "missing runtime",
    )
    expected = validate_audit(data["audit"], reference, dense, layout)
    result = summarize(data["trials"], expected)
    check(digest(result) == digest(data["report"]), "stale comparison")
    return result, layout
