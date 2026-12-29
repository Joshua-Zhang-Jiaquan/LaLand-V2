"""Run compact, deterministic numerical checks using the frozen native implementation."""

import argparse
import json
from pathlib import Path
import torch

from training.config import identity
from . import online, protocol, recurrence, seed_reference, state

RELEASE = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"
TRAINER = "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284"
MATRIX = "c7250cc4b1ae8b7dd4fbd68ccb2d024dab4aaa67bda477f53cc7e47ec7261a63"


def checks(rows, bf16=False):
    for stats in rows.values():
        assert stats["grad"]["rel_l2"] < (1.0e-2 if bf16 else 5.0e-6)
        assert stats["loss_abs"] < 1.0e-5
        assert stats.get("checkpoint_max_abs", 0) == 0


def run():
    if not __debug__:
        raise RuntimeError("checks require Python assertions")
    torch.set_num_threads(1)
    assert torch.empty(()).device.type == "cpu"
    fingerprint = identity("research")
    if fingerprint != TRAINER:
        raise ValueError("Use the pinned native research release listed in README")
    out = dict(
        native=RELEASE,
        research_identity=fingerprint,
        campaign_matrix_sha256=MATRIX,
        torch=torch.__version__,
        scope="synthetic tiny CPU",
        anchor="17",
        sequence_length=224,
        stream_segment=64,
        stream_group=2,
        seed=42,
        row_seeds=online.SEEDS,
        placement=protocol.placement(),
        initialization=protocol.initialization(),
        teacher=protocol.teacher(),
        seeds={k: seed_reference.seed_effect(k) for k in ("22", "23", "24")},
        memory={k: recurrence.compare(k) for k in recurrence.POLICIES},
        state={k: state.compare(k) for k in ("21", "22", "23", "24", "31", "32", "33")},
        prefix={k: protocol.causality(k) for k in online.VARIANTS},
        replay={},
    )
    for mode in out["memory"].values():
        assert all(v["rel_l2"] < 5.0e-6 for v in mode.values())
    for stats in out["state"].values():
        assert max(stats[k]["rel_l2"] for k in ("output", "grad")) < 5.0e-6
    assert all(e["max_abs_live_error"] < 1.0e-5 for e in out["prefix"].values())
    assert out["teacher"]["token_ce"] == out["teacher"]["ce_gradient"] == 0
    assert min(out["teacher"][k] for k in ("aux", "aux_gradient")) > 0
    for key in online.VARIANTS:
        row = out["replay"][key] = {}
        for precision in ("fp32", "bf16"):
            bf16 = precision == "bf16"
            row[precision] = online.compare(key, bf16)
            checks(row[precision], bf16)
        print("passed", key, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = run()
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
