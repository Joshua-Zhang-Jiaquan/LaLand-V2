"""Serial CPU probe on generated IDs, including the maximum supported index length."""

import argparse
import gc
import json
import resource
import time
import weakref
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

import architecture
from architecture import archive, lexical


def merge(totals, report):
    for key, n in report.items():
        if key in ("index_bytes", "raw_id_bytes"):
            totals[key] = max(totals[key], n)
        else:
            totals[key] += n


@torch.no_grad()
def prefill(tokens, segment):
    pages = tokens.reshape(len(tokens), -1, 16)
    index = ids = None
    position = 0
    reads = []
    totals = Counter()
    begin = time.process_time()
    for piece in pages.split(segment // 16, 1):
        pos = position + torch.arange(0, piece.size(1), 2)
        ids = archive.Pages.append(ids, piece)
        diag = {}
        ranked, index = lexical.lookup(
            piece, pos, position, index, ids, len(tokens), diagnostics=diag
        )
        merge(totals, diag["lexical"])
        reads.append(ranked)
        position += piece.size(1)
    elapsed = time.process_time() - begin
    result = torch.cat(reads, 1)
    assert result.shape == (len(tokens), tokens.size(1) // 32, 62)
    assert totals["index_bytes"] == index.numel() * index.element_size()
    assert totals["raw_id_bytes"] == sum(x.numel() * x.element_size() for x in ids.chunks)
    assert totals["posting_probes"] == result.numel()
    return (
        dict(
            segment=segment,
            positions=tokens.size(1),
            measurements=totals,
            cpu_ms=round(1000 * elapsed, 3),
            valid_candidates=int((result >= 0).sum()),
            index_occupied=int((index >= 0).sum()),
        ),
        result,
        index,
    )


def train(net, rows, policy, segment, group):
    original = lexical.lookup
    totals = Counter()
    refs = []
    elapsed = 0

    def recorded(*args, **kwargs):
        nonlocal elapsed
        kwargs["diagnostics"] = {}
        start = time.process_time()
        ranked, index = original(*args, **kwargs)
        elapsed += time.process_time() - start
        merge(totals, kwargs["diagnostics"]["lexical"])
        refs.append(weakref.ref(index))
        return ranked, index

    net.zero_grad(set_to_none=True)
    with patch.object(lexical, "lookup", recorded):
        start = time.process_time()
        result = net(*rows, policy=policy, segment=segment, group=group)
        loss = result[0].mean() / rows[0].size(1)
        middle = time.process_time()
        gc.collect()
        retained = sum(ref() is not None for ref in refs)
        forward = len(refs)
        before = time.process_time()
        loss.backward()
        stop = time.process_time()
    gradients = {
        name: w.grad.detach().clone() for name, w in net.named_parameters() if w.requires_grad
    }
    assert all(g.isfinite().all() for g in gradients.values()) and loss.isfinite()
    return (
        dict(
            positions=rows[0].size(1),
            objective=float(loss.detach()),
            policy=policy,
            segment=segment,
            group=group,
            forward_lookups=forward,
            replay_lookups=len(refs) - forward,
            index_snapshots_before_backward=retained,
            including_replay=totals,
            forward_ms=round(1000 * (middle - start), 3),
            backward_ms=round(1000 * (stop - before), 3),
            lexical_cpu_ms=round(1000 * elapsed, 3),
        ),
        gradients,
    )


def run():
    torch.set_num_threads(1)
    torch.manual_seed(192)
    tokens = torch.randint(248070, (1, 524288), dtype=torch.int32)
    indexed = []
    prefill(tokens[:, :1024], 1024)
    for n, segments in [(16384, (16384, 4096)), (524288, (8192, 4096))]:
        baseline = None
        for width in segments:
            record, ranked, index = prefill(tokens[:, :n], width)
            if baseline is None:
                baseline = (ranked, index)
            else:
                assert torch.equal(baseline[0], ranked) and torch.equal(baseline[1], index)
            indexed.append(record)
    c = architecture.preset(
        "tiny",
        memory="gated",
        retrieval="lexical",
        supervision="none",
        refinement="deterministic",
        rounds=2,
        location="persistent",
        copy_dim=64,
    )
    model = architecture.build_model(c)

    def data(n):
        x = tokens[:, :n].long() % c.text_vocab
        return x, *architecture.corruption(x, x.eq(-1), 918)

    train(model, data(128), None, 64, 2)
    rows = data(16384)
    packed, g0 = train(model, rows, (2, 1536, 64), 16384, 1)
    streamed, g1 = train(model, rows, None, 4096, 2)
    assert abs(packed["objective"] - streamed["objective"]) < 1e-5
    assert set(g0) == set(g1)
    for key, g in g0.items():
        torch.testing.assert_close(g, g1[key], atol=1e-5, rtol=1e-3, msg=key)
    return dict(
        platform="CPU FP32 synthetic",
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        seed=192,
        batch=1,
        index_only=indexed,
        training=[packed, streamed],
        trainable_gradient_tensors=len(g0),
        peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("use a fresh local output path")
    output = run()
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(output))
