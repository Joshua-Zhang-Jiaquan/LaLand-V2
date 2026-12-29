"""Cold and already-prepared CPU controls. Synthetic, single-thread, tiny weights."""

from contextlib import contextmanager
import argparse
import itertools
import json
from statistics import median
from time import perf_counter_ns

import torch

from architecture import build_model, preset
from evaluation import inference
from resource_audit.reuse import ProjectionCache
from .audit import same
from .replica import prepared


@contextmanager
def open_reader(native, kind):
    if kind == "native":
        yield native
    elif kind == "output_only":
        yield ProjectionCache(native)
    elif kind == "replica":
        with prepared(native) as r:
            yield r
    else:
        raise ValueError("unknown reader")


def trial(m, kind, prompt):
    start = perf_counter_ns()
    with open_reader(m, kind) as reader:
        ready = perf_counter_ns()
        if prompt is None:
            result = reader.predict(None, generate=False)
        else:
            ctx = inference.prefill(reader, prompt, seeds=(539,))
            result = inference.generate(reader, ctx, 64)
        done = perf_counter_ns()
        # Avoid retaining an output-only cache in a local variable past the timer.
        del reader
    closed = perf_counter_ns()
    return result, dict(
        prepare_ns=ready - start,
        work_ns=done - ready,
        release_ns=closed - done,
        cold_ns=closed - start,
    )


def measure(m, prompt):
    methods = ("native", "output_only", "replica")
    rows = {name: [] for name in methods}
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        expected, _ = trial(m, "native", prompt)
        for name in methods:
            same(expected, trial(m, name, prompt)[0])
        for order in itertools.permutations(methods):
            for name in order:
                out, times = trial(m, name, prompt)
                same(expected, out)
                rows[name].append(times)
    return {
        k: dict(
            p50={f: median(row[f] for row in v) for f in v[0]},
            cold_ns=[row["cold_ns"] for row in v],
        )
        for k, v in rows.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarter-width", action="store_true")
    quarter = parser.parse_args().quarter_width
    torch.set_num_threads(1)
    results = {}
    for decoder in ("ar", "diffusion"):
        torch.manual_seed(196)
        cfg = preset(
            "tiny",
            d_model=64,
            embed_width=128,
            text_vocab=32768,
            vocab_size=33024,
            mask_id=33023,
            ffn=128,
            body_ffn=128,
            retrieval="lexical",
            memory="gated",
            supervision="none",
            copy_dim=64,
            decoder=decoder,
        )
        if quarter:
            cfg = preset(
                "200m",
                d_model=160,
                embed_width=64,
                ffn=512,
                body_ffn=464,
                text_vocab=62018,
                vocab_size=62080,
                mask_id=62079,
                router_dim=32,
                retrieval="lexical",
                memory="gated",
                supervision="none",
                copy_dim=64,
                decoder=decoder,
            )
        m = build_model(cfg).eval()
        prompt = torch.randint(0, cfg.text_vocab, (1, 128))
        results[decoder] = dict(one_score=measure(m, None), generate_64=measure(m, prompt))
        del m
    print(
        json.dumps(
            dict(
                torch_version=str(torch.__version__),
                batch=1,
                threads=torch.get_num_threads(),
                text_rows=cfg.text_vocab,
                embedding_width=cfg.embed_width,
                hidden=cfg.d_model,
                decoder_layers=cfg.denoiser_layers,
                encoder_layers=cfg.encoder_layers,
                all_outputs_equal=True,
                repetitions=6,
                results=results,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
