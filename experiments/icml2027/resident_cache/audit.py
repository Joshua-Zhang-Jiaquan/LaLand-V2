"""Track simultaneously live K/V snapshots in short generated CPU requests.

The observer holds only weak tensor references. Results exclude temporary workspace
and are independent of the process allocator's cached pages.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from weakref import WeakValueDictionary

import torch
from controls import Control, preset
from evaluation import inference

from .reader import Reader
from .storage import Span, require


def _objects(field):
    if isinstance(field, Span):
        yield field._buffer.data
    elif isinstance(field, torch.Tensor):
        yield field
    elif field is not None:
        yield from field.chunks


class Live:
    def __init__(self):
        self.aliases = WeakValueDictionary()
        self.points = []
        self.digest = sha256()

    def observe(self, hidden, state):
        for layer in state.layers:
            for entry in (layer.keys, layer.values, layer.partial_k, layer.partial_v):
                for t in _objects(entry):
                    require(t.dtype == torch.bfloat16, "expected BF16 history")
                    self.aliases[id(t)] = t
        sizes = {}
        for t in self.aliases.values():
            store = t.untyped_storage()
            sizes[store.data_ptr()] = store.nbytes()
        self.points.append((state.length, sum(sizes.values())))
        for x in (
            hidden,
            state.last,
            state.mass,
            *(() if state.index is None else (state.index.selected,)),
        ):
            self.digest.update(str((x.dtype, list(x.shape))).encode("ascii"))
            self.digest.update(
                x.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            )


class _Observe:
    """Apply the unmodified outer commit and decode loops, count each returned layer cache."""

    commit = Control.commit
    predict = Control.predict

    def __init__(self, inner):
        self.inner = inner
        self.trace = Live()

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def hidden_causal(self, *args, **kw):
        output, state = self.inner.hidden_causal(*args, **kw)
        self.trace.observe(output, state)
        return output, state


def _pass(model, ids, cut, served):
    # Keep a caller's original Context alive for the full decode, exactly as in
    # _serving_call. For the short grid only, shrink the initial prefill chunks.
    m = _Observe(model)
    b, n = ids.shape
    stop = n - 256 if served else n
    seeds = tuple(42 + 1000003 * i for i in range(b))
    prefix = ids[:, :stop]
    if cut == 4096 and served:
        ctx = inference.prefill(m, prefix, seeds)
    elif cut == 4096:
        state = inference._commit(m, prefix, None, seeds)
        del state
    else:
        s = None
        for part in prefix.split(cut, 1):
            s = m.commit(part, s, seeds=seeds)
        ctx = inference.Context(s, ids[:, :0], seeds, stop)
        del s
    if served:
        output, ended, count = inference.generate(m, ctx, 256)
        require(
            not any(ended) and count == 256 * b and all(len(x) == 256 for x in output), "generation"
        )
        m.trace.digest.update(json.dumps(output, separators=(",", ":")).encode())
    require(m.trace.points[-1][0] == n, "incomplete request")
    return m.trace


@torch.no_grad()
def one(family, batch, span, cut, served):
    require(
        (span, cut, batch) in ((2048, 1024, 1), (2048, 1024, 8), (16384, 4096, 1))
        and family in ("dense", "sparse", "hybrid")
        and type(served) is bool,
        "short fixture only",
    )
    cfg = preset("tiny", family, layers=2, d_model=16, n_heads=2, kv_heads=2, ffn=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7719)
        native = Control(cfg).eval()
        ids = torch.randint(cfg.text_vocab, (batch, span))
    student = Reader(native, capacity=span)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        a, b = (_pass(m, ids, cut, served) for m in (native, student))
    require(a.digest.digest() == b.digest.digest(), "generated trajectory changed")
    require([n for n, _ in a.points] == [n for n, _ in b.points], "commit schedule changed")
    scale = 2 * 2 * cfg.layers * cfg.kv_heads * cfg.dh * batch
    initial = span - 256 if served else span
    ends = list(range(cut, initial, cut)) + [initial] + list(range(initial + 1, span + 1))
    require([n for n, _ in a.points] == ends, "unexpected exposure")
    dense = family == "dense"
    # Independent expectations for these powers of two. Compare every append.
    ref, trial = [], []
    for i, n in enumerate(ends):
        prev = ends[i - 1] if i else 0
        if n <= initial:
            if dense:
                live = n + prev
            else:
                # Full dyadic cut coalesces with one chunk per trailing zero.
                fresh = n - prev
                merged = (n & -n) if fresh == cut else fresh
                live = prev + merged
        elif dense:
            block = (n - 1) // 32 * 32
            live = sum({initial, block, prev, n})
        else:
            # An incomplete block clones its partial prefix. A closed block
            # doubles only into earlier generated blocks, never into the prompt.
            merged = (n - initial) & -(n - initial)
            fresh = (n % 32) or merged
            live = prev + fresh
        ref.append((n, live * scale))
        extra = 0 if dense or n <= initial else n % 32 + (n - 1) % 32
        trial.append((n, (span + extra) * scale))
    require(a.points == ref and b.points == trial, "unexpected live K/V storage")
    require(
        student.counts
        == dict(
            allocations=2 * cfg.layers, allocated_bytes=span * scale, written_bytes=span * scale
        ),
        "unexpected write or fork",
    )
    return dict(
        family=family,
        batch=batch,
        span=span,
        cut=cut,
        served=served,
        calls=len(ends),
        bytes_per_position=scale,
        final_payload=span * scale,
        native_peak=max(k for _, k in ref),
        resident_peak=max(k for _, k in trial),
        counts=dict(student.counts),
        trajectory=a.digest.hexdigest(),
        timeline=sha256(
            json.dumps([a.points, b.points], separators=(",", ":")).encode()
        ).hexdigest(),
    )


def run():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized(),
        "CPU only and single threaded",
    )
    return dict(
        synthetic=True,
        approved=False,
        device="cpu",
        torch=str(torch.__version__),
        rows=[
            one(fam, batch, n, c, served)
            for n, c, batch in ((2048, 1024, 1), (2048, 1024, 8), (16384, 4096, 1))
            for fam in ("dense", "sparse", "hybrid")
            for served in (False, True)
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    require(
        args.out.is_absolute() and not args.out.is_symlink() and not args.out.exists(),
        "use fresh absolute output",
    )
    result = run()
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
