"""Reproduce the synthetic resource receipt on one CPU thread."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten

import architecture
from architecture import build_model, preset
from evaluation import inference
from long_probe import schema
import model as block

from .budget import WIDTHS, account, archive_trial, branch_budget
from .observe import Observe, size, synthetic_derivatives
from .reuse import ProjectionCache, shared_continuation_nll


def fingerprint():
    # Source only. Avoid opening weights, configs, bundles, manifests or user files.
    paths = [Path(block.__file__), Path(inference.__file__), Path(schema.__file__)]
    paths.extend(
        (
            paths[1].with_name("serving.py"),
            paths[1].with_name("long_context.py"),
            paths[2].with_name("kv.py"),
            paths[2].with_name("checks.py"),
        )
    )
    paths.extend(sorted(Path(architecture.__file__).parent.glob("*.py")))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


NATIVE = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"
PROBE = "ebdcad00e9cfa5adfda921433c6fbeea4f4de9b0331c2f70b8ae236fec4689d0"
SOURCE = "18a13e036c1b760ccb612442d9918080da71975031ac9117bec5a80a5f1fe77e"
CHECK = (
    "weight_cast_values",
    "table_casts",
    "plan_calls",
    "archive_merge_bytes",
    "chunk_gather_bytes",
    "correction_macs",
    "carry_bytes",
    "lexical_clone_bytes",
)


def require(equal, name):
    if not equal:
        raise ValueError(f"failed {name}")


def compare_trees(x, y):
    tx, sx = tree_flatten(x)
    ty, sy = tree_flatten(y)
    require(sx == sy, "state topology")
    for left, right in zip(tx, ty, strict=True):
        if torch.is_tensor(left):
            require(
                left.dtype == right.dtype
                and left.shape == right.shape
                and torch.equal(left, right),
                "tensor equality",
            )
        else:
            require(left == right, "non-tensor state")


def tiny(cfg, *, batch=1, prompt=64, blocks=3):
    if cfg.name != "tiny" or cfg.d_model > 64 or batch > 2 or blocks > 4:
        raise ValueError("tiny trace only")
    torch.manual_seed(67)
    m = build_model(cfg).eval()
    p = torch.randint(cfg.text_vocab, (batch, prompt))
    target = torch.randint(cfg.text_vocab, (batch, 64))
    expected = account(cfg, prompt, 32 * blocks, batch=batch)

    def run(model):
        ctx = inference.prefill(model, p)
        summaries = []
        for _ in range(blocks):
            logits, tokens, pages, _, state = inference.read(model, ctx, True)
            summaries.append((logits, tokens, pages))
            ctx = inference.Context(state, p[:, :0], ctx.seeds, ctx.length + 32)
        return summaries, ctx.state

    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        with Observe(m).record() as obs:
            x = run(m)
        obs.counts["carry_bytes"] = sum(
            size(t) for t in tree_flatten(x[1])[0] if torch.is_tensor(t)
        )
        for key in CHECK:
            require(obs.counts[key] == expected[key], key)
        with Observe(m).record() as cached:
            y = run(ProjectionCache(m))
        compare_trees(x, y)
        require(cached.counts["table_casts"] == 1, "projection cache")
        saved = 2 * (obs.counts["weight_cast_values"] - cached.counts["weight_cast_values"])
        require(saved == expected["avoided_bf16_cast_bytes"], "saved cast outputs")
        ctx = inference.prefill(m, p)
        with Observe(m).record() as old:
            loss = inference.continuation_nll(m, ctx, target)
        with Observe(m).record() as new:
            revised = shared_continuation_nll(ProjectionCache(m), ctx, target)
        compare_trees(loss, revised)
        for mode, trace in (("strict", old), ("shared", new)):
            total = account(cfg, prompt, 64, mode, batch)
            prefix = account(cfg, prompt, 0, mode, batch)
            if mode == "shared":
                total["table_casts"] = 1
                total["weight_cast_values"] -= total["avoided_bf16_cast_bytes"] // 2
            for key in CHECK:
                if key == "carry_bytes":
                    continue
                require(trace.counts[key] == total[key] - prefix[key], mode + " " + key)
        return dict(
            generation={k: obs.counts[k] for k in CHECK},
            avoided_cast_output_bytes=saved,
            strict_calls=old.counts["plan_calls"],
            shared_calls=new.counts["plan_calls"],
            equal_logits_tokens_routes_state_and_nll=True,
        )


def probe_grid():
    rows = {}
    for case in schema.GRID:
        trial = archive_trial(
            case.width,
            case.segment,
            batch=case.batch,
            prior=case.prior,
            heads=case.heads,
            dim=case.dim,
        )
        expected = schema.expected_kv(case)
        require(
            trial["output_bytes"] * schema.WORLD == 2 * expected["sum_output_values"],
            "probe outputs",
        )
        require(
            trial["input_gradient_bytes"] * schema.WORLD == 2 * expected["sum_gradient_values"],
            "probe inputs",
        )
        rows[case.name] = trial
    return rows


def tiny_derivatives(pattern, replay):
    actual = synthetic_derivatives(prior=128, pattern=pattern, checkpoint=replay)
    analytic = archive_trial(1024, 128, prior=128, dim=8)
    for k in ("output_bytes", "input_gradient_bytes", "original_backward_zero_bytes"):
        require(actual[k] == analytic[k], k)
    require(
        actual["cpu_index_put_bytes"] == actual["original_backward_zero_bytes"], "CPU index scatter"
    )
    return actual


def profiles():
    # Representative configurations explicitly constructed from the frozen presets.
    # Decode-all extrapolations start with a sentinel. They are not serving benchmarks.
    selected = (
        "commits",
        "plan_calls",
        "plan_blocks",
        "decoder_passes",
        "table_casts",
        "carry_bytes",
        "archive_merge_bytes",
        "chunk_gather_bytes",
        "index_snapshot_bytes",
        "bf16_cast_output_bytes",
        "avoided_bf16_cast_bytes",
        "correction_macs",
    )

    def take(a):
        return {k: a[k] for k in selected}

    result = {}
    for size in ("200m", "1b"):
        for decoder in ("diffusion", "ar"):
            c = preset(
                size,
                decoder=decoder,
                retrieval="lexical",
                supervision="none",
                memory="gated",
                copy_dim=64,
            )
            runs = {}
            for n in WIDTHS:
                runs[n] = dict(
                    full_prefill=take(account(c, n)),
                    serving_request=take(account(c, n - 256, 256)),
                    decode_from_empty=take(account(c, 0, n)),
                )
            result[size + "_" + decoder] = runs
    return result


def contrasts():
    c = preset("200m", retrieval="lexical", memory="gated", copy_dim=64, supervision="none")

    rows = {}
    for kind in ("lexical", "indexed", "exhaustive"):
        for n in (16384, 524288):
            arm = replace(c, retrieval=kind)
            y = account(arm, 0, n)
            rows[f"{kind}_{n}"] = {
                k: y[k]
                for k in (
                    "coarse_dots",
                    "pool_input_bytes",
                    "dense_concat_bytes",
                    "fine_dots",
                    "lexical_candidate_slots",
                    "chunk_gather_bytes",
                    "peak_chunks",
                    "archive_merge_bytes",
                    "carry_bytes",
                    "index_snapshot_bytes",
                )
            }
    return dict(
        five_way_synthetic={
            f"{n}_{p}": branch_budget(c, n, p)
            for n in (16384, 524288)
            for p in (16, n // 2, n - 512)
        },
        lookup_decode_from_empty=rows,
        strict_256=account(c, 524032, 256, "strict"),
        shared_256=account(c, 524032, 256, "shared"),
        generation_256=account(c, 524032, 256),
        persistent_generation_256=account(
            replace(c, refinement="deterministic", rounds=2, location="persistent"), 524032, 256
        ),
    )


def receipt():
    require(fingerprint() == SOURCE, "frozen source identity")
    traces = {}
    for route, memory, decoder, persistent in (
        ("lexical", "gated", "diffusion", False),
        ("indexed", "additive", "diffusion", True),
        ("exhaustive", "write", "ar", False),
        ("lexical", "forget", "ar", True),
    ):
        options = (
            dict(refinement="diffusion", location="persistent", rounds=2) if persistent else {}
        )
        cfg = preset(
            "tiny",
            retrieval=route,
            supervision="none",
            memory=memory,
            decoder=decoder,
            copy_dim=64,
            **options,
        )
        traces[route + "_" + memory + "_" + decoder] = tiny(cfg)
    return dict(
        native=NATIVE,
        probe=PROBE,
        source_sha256=SOURCE,
        cpu_tiny=traces,
        synthetic_backward={
            p: tiny_derivatives(p, p == "mixed") for p in ("mixed", "empty", "repeat")
        },
        probe_grid_original_no_replay=probe_grid(),
        archive_extrapolations={n: archive_trial(n, 4096) for n in WIDTHS},
        aligned_batch1=profiles(),
        contrasts=contrasts(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(receipt(), sort_keys=True, indent=2))
