"""Read only the two completed selector development packets and emit aggregates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from chain_dev import mix
from chain_pointer.receipts import STATE
from chain_transfer.audit import ARTIFACT
from evidence_guard.gate import require
from pair_pointer.receipts import MODEL_SHA256
from selective_copy.receipts import RULES_SHA256
from . import answers, numerical, synthetic, text
from .gate import Gates, RULES

DESIGN = "6aec93ee5c8caba51358a4c2a41f3ea324a4c19c486f9c20d9843db2d98a4b3e"
TEXT = "b335667e5375508b7d390079750d090d4957f170fd3131351c6022e0f403c43b"
GENERATION = "02fe4077a4035a3cfca3db6495ab4b81b3e7866fc7880cc3b93e3b1696d62911"
HERE = Path(__file__).resolve().parent
DEPENDENCIES = (
    "chain_dev",
    "chain_pointer",
    "chain_transfer",
    "selective_copy",
    "evidence_guard",
    "pair_pointer",
    "content_reader",
    "bridge_probe",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    require(sha(HERE / "DESIGN.md") == DESIGN, "changed frozen protocol")
    code = {
        str(f.relative_to(HERE.parent)): sha(f)
        for package in (*DEPENDENCIES, HERE.name)
        for f in (HERE.parent / package).glob("*.py")
    }
    return dict(
        version="selector-stability-v1",
        design=DESIGN,
        split="development",
        posthoc=True,
        rules=list(RULES),
        native="frozen-s17",
        training_seed=42,
        step=512,
        native_precision="cpu-bf16",
        raw_id_precision="cpu-fp32",
        mixture_beta=mix.BETA,
        completion=dict(text=TEXT, generation=GENERATION),
        weights=dict(relay=STATE, companion=MODEL_SHA256, selector=ARTIFACT, rules=RULES_SHA256),
        observer=hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        draws=text.language.DRAWS,
        unit="stratified document",
        text_seed=text.language.SEED,
        generation_seed=42,
        delta="policy minus native",
    )


def compute(group):
    return dict(
        blocks=group,
        extra_raw_id_evaluations_stable=group * mix.N,
        extra_companion_evaluations_for_both_joint_controls=group,
        extra_archive_lookups_for_gates=0,
        extra_neural_calls_for_gates=0,
    )


def run(root, selector, language, generation):
    require(
        torch.get_num_threads() == 1
        and torch.get_default_dtype() == torch.float32
        and torch.get_default_device().type == "cpu",
        "one FP32 CPU thread required",
    )
    before = identity()
    require(
        sha(language / "complete.json") == TEXT and sha(generation / "complete.json") == GENERATION,
        "wrong completion pin",
    )
    generated = synthetic.diagnostics()
    control = numerical.check()
    frozen = mix.Frozen(selector)
    gates = Gates()
    prediction = answers.replay(root, generation, GENERATION, frozen, gates)
    natural = text.replay(root, language, TEXT, frozen, gates)
    require(before == identity(), "observer changed during replay")
    count = prediction["linked"]["overall"]["rules"]["native"]["queries"]
    singles = sum(k["rules"]["native"]["queries"] for k in prediction["single"].values())
    blocks = sum(
        natural[str(cap)]["rules"]["native"]["total"]["blocks"] for cap in text.language.SIZES
    )
    require((count, singles, blocks) == (512, 240, 4096), "incomplete development replay")
    return dict(
        source=before,
        additional_compute=dict(
            text=compute(blocks), linked=compute(count), single=compute(singles)
        ),
        generated_cases=generated,
        numerical_control=control,
        text=natural,
        answers=prediction,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "selector", "text", "generation"):
        cli.add_argument("--" + field, type=Path, required=True)
    a = cli.parse_args()
    out = run(a.data, a.selector, a.text, a.generation)
    print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
