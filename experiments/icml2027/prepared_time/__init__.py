"""Recompute application costs and authenticate both reference decoders."""

from pathlib import Path

from incremental_time import CHECKPOINT, verify as verify_previous
from restart_audit import check, digest, file_hash, read
from .stats import summarize

HERE = Path(__file__).resolve().parent
SPEC = "f25f02df466f6589b9f706c4bec435e7571504905059d4b1e729f71cb75be358"
PARENT = "e93ef081e1e82e503e6e2a5da8e2eb3ed38cb87ab39b5ad20b1e4ebc7e28884a"


def files():
    names = (
        "prepared_time/__init__.py", "prepared_time/stats.py", "prepared_time/run.py",
        "prepared_time/trial.py", "prepared_incremental/__init__.py",
        "prepared_inference/audit.py", "prepared_inference/replica.py",
        "incremental_time/audit.py", "incremental_time/run.py",
        "read_incremental/__init__.py", "read_time_131/__init__.py",
        "read_time_131/run.py", "dual_greedy/f2.py", "reader_cost/__init__.py",
        "suffix_cache/oracle.py",
    )
    return {s: file_hash(HERE.parent / s) for s in names}


def baseline():
    check(file_hash(HERE / "DESIGN.md") == SPEC, "design changed")
    prev = read(HERE.parent / "incremental_time" / "trained-11394.json", PARENT)
    verify_previous(prev)
    return {key: prev["observed"][key] for key in "CD"}, prev["input_commitments"]


def conversions(x):
    check(set(x) == {"table_casts", "weight_cast_values", "other_cast_values"}
          and all(type(v) is int and v >= 0 for v in x.values()), "invalid conversions")


def check_audit(data, reference):
    check(set(data) == {"repeat", "clean"}, "missing input")
    layout = None
    for label, group in data.items():
        check(set(group) == {"AC", "BD"}, "missing audit")
        for pair, audit in group.items():
            base = reference[pair[1]]
            result = audit["common"]
            signature = result["observed"]
            check(result["work"] == base["work"]
                  and (result == base if label == "repeat" else signature["active"] == 0)
                  and signature["accepted"] == 64 and signature["prefix"] == 130816
                  and signature["decode_queries"] == 4
                  and signature["prefill_queries"] == 0 and signature["lexical"] == 130816
                  and signature["posterior_nll"] >= 0, "audit mismatch")
            hashes = audit["traces"]
            check(set(hashes) == set(pair) and hashes[pair[0]] == hashes[pair[1]]
                  and len(hashes[pair[0]]) == 64, "dense disagreement")
            a, b = [audit["counts"][k] for k in pair]
            check(a["body"] == b["body"] == base["work"]["body_positions_per_layer"]
                  and a["layout"] is None and a["setup"] is None, "incorrect body")
            for val in (a["forward"], b["setup"], b["forward"]):
                conversions(val)
            cfg = b["layout"]
            if layout is None:
                layout = cfg
            check(cfg == layout and all(type(v) is int and v >= 0 for v in cfg.values())
                  and cfg["additional_storage_bytes"] == 2 * cfg["prepared_bf16_values"]
                  + 4 * cfg["retained_fp32_values"]
                  and cfg["source_storage_bytes"] == 4 * (
                      cfg["prepared_bf16_values"] + cfg["retained_fp32_values"]
                  ), "invalid storage")
            check(a["forward"]["table_casts"] == 64 and a["forward"]["weight_cast_values"] > 0
                  and b["setup"]["table_casts"] == 1
                  and b["setup"]["weight_cast_values"] == cfg["prepared_bf16_values"]
                  and b["forward"]["weight_cast_values"] == b["forward"]["table_casts"] == 0,
                  "unverified weight conversion")
    return layout


def verify(data):
    reference, fixtures = baseline()
    check(data["version"] == "prepared-131k-v1" and data["inputs"] == fixtures
          and data["files"] == files() and data["design"] == SPEC and data["parent"] == PARENT
          and data["checkpoint"] == CHECKPOINT and data["device"] == "cpu"
          and data["seed"] == 42 and data["step"] == 11394 and data["precision"] == "BF16"
          and data["threads"] == data["batch"] == 1 and data["split"] == "generated",
          "wrong experiment")
    layout = check_audit(data["audit"], reference)
    expected = summarize(data["trials"], reference)
    check(digest(expected) == digest(data["report"]), "wrong paired time")
    return expected, layout
