"""Projection-boundary and prediction changes on the full-context CPU F2."""

from pathlib import Path

from incremental_time import verify as original, CHECKPOINT
from restart_audit import check, digest, file_hash, read

HERE = Path(__file__).resolve().parent
DESIGN = "f3b30ce7381c32fcdc1c25518717259186156500db2214c8e04f606f375e79a8"
REFERENCE = "e93ef081e1e82e503e6e2a5da8e2eb3ed38cb87ab39b5ad20b1e4ebc7e28884a"
PATHS = ("incremental", "keys", "queries", "both")
PROBES = ("repeat", "clean")


def sources():
    return {p: file_hash(HERE.parent / p) for p in (
        "attention_numerics/__init__.py", "attention_numerics/run.py",
        "fixed_attention/__init__.py", "fixed_attention/trace.py",
        "architecture/decoder.py", "read_incremental/__init__.py",
        "incremental_time/audit.py", "incremental_time/run.py",
        "confirmation_training/binding.py",
    )}


def controls():
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "changed design")
    old = read(HERE.parent / "incremental_time" / "trained-11394.json", REFERENCE)
    original(old)
    return old


def validate(d):
    old = controls()
    check(d["version"] == "decoder-shapes-v1" and d["parent"] == REFERENCE
          and d["design"] == DESIGN and d["files"] == sources()
          and d["inputs"] == old["input_commitments"] and d["split"] == "generated"
          and d["threads"] == 1 and d["device"] == "cpu" and d["precision"] == "BF16"
          and d["step"] == 11394 and d["checkpoint"] == CHECKPOINT
          and d["seed"] == 42 and set(d["measurements"]) == set(PROBES),
          "invalid evidence")
    for label, data in d["measurements"].items():
        check(set(data) == set(PATHS), "missing shape")
        check(digest(data["incremental"]["scores"]) ==
              digest(old["numerics"][label]["CD"]), "control mismatch")
        for name, out in data.items():
            stats, hist = out["scores"], out["first"]
            check(stats["targets"] == 64 and sum(hist.values()) == 64
                  and all(type(n) is int and 0 < n <= 64 for n in hist.values()),
                  "missing decisions")
            check(stats["means"]["native"] == old["numerics"][label]["CD"]["means"]["native"],
                  "reference changed")
            for key in hist:
                if key != "equal":
                    body, i, op, edge = key.split(".")
                    check(body == "body" and 0 <= int(i) < 28 and
                          op in ("qkv", "out", "gate_up", "down") and edge in ("input", "output"),
                          "unknown boundary")
            check(all(0 <= stats[q] <= 64 for q in (
                "different_logits", "pointer_support_changes", "base_changes",
                "greedy_changes", "changed_decisions",
            )) and 0 <= stats["max_posterior_tv"] <= 1.0000001
                and out["calls"] == old["observed"]["D"]["work"], "changed work")
            for k in ("intact", "candidate"):
                check(len(out[k]) == 64, "trace fingerprint")
    return d["measurements"]
