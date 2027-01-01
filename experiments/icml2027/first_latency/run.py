"""One checkpoint, two read-only views, fresh prefix and decode for every request."""
from argparse import ArgumentParser
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
import sys

import torch

import boundary_snapshot as boundary
import cycle_four
import historical_reader
from distant_sums.reader import load
from first_read.score import as_single
from read_time_131.run import meter
from reader_cost import stamp
from restart_audit import check, file_hash, read
from . import (ACCEPT, CASES, CHECKPOINT, CLOCKS, ORDERS, PREFIX, ROUNDS,
               fixture, provenance, summarize, verify)


def authenticated(root, identity):
    folder = Path(cycle_four.__file__).resolve().parent
    manifest = read(historical_reader.HERE / "files.json", historical_reader.REGISTERED)
    check({p.name: file_hash(p) for p in folder.iterdir() if p.suffix in (".py", ".sh")}
          == manifest, "use historical_reader.launch")
    rid = boundary.ident("F2", 11778, CHECKPOINT)
    path = root / "results" / rid / "step-011778.pt"
    check(path.resolve(strict=True) == path, "use the absolute checkpoint root")
    meta = read(path.with_suffix(".json"), identity["sidecar"])
    boundary.link(meta, 11778, "F2", rid)
    net, found = load(path, CHECKPOINT, 16384)
    check(found == dict(arm="F2", cycle=4, step=11778, checkpoint=CHECKPOINT, seed=42,
                        source=boundary.SOURCE, release=boundary.RELEASE, positions=10**10)
          and not net.training and net.cfg.text_vocab == 248070, "wrong F2 endpoint")
    return net


def signature(tensors):
    h = sha256()
    for x in tensors:
        check(torch.isfinite(x).all(), "nonfinite output")
        h.update(f"{tuple(x.shape)} {x.dtype}\0".encode())
        h.update(x.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def request(net, prefix, forced, case, *, counts=None, rounds=None):
    check(prefix.shape == (1, PREFIX) and len(forced) == ACCEPT
          and torch.is_inference_mode_enabled() and torch.is_autocast_enabled("cpu")
          and torch.get_autocast_dtype("cpu") == torch.bfloat16
          and not torch.is_autocast_cache_enabled(), "incompatible request")
    diag = None if rounds is None else {"rounds": rounds}
    scores, greedy = [], []
    gc.collect()
    start = stamp()
    state = net.commit(prefix, seeds=42)
    ready = stamp()
    if counts is not None:
        check(counts["reader"] == counts["query"] == 0, "prefill issued a query")
    y = prefix.new_full((1, 1, 32), net.cfg.mask_id)
    rot = net.rotation(y, PREFIX)
    plan, bank, pages, _, _ = net.prepare(y, rot, False, False, state, diagnostics=diag,
                                         seeds=42, read_only=True)
    t = y.new_ones((1, 1))
    prepared = stamp()
    for slot in range(ACCEPT):
        hidden, _, _ = net.denoise(y, t, rot, plan, bank)
        logits = net.score_slots(hidden, bank, (slice(None), 0, slot))
        scores.append(logits)
        greedy.append(logits.argmax(-1))
        y[0, 0, slot] = forced[slot]
        if slot == 0:
            first = stamp()
    end = stamp()
    # Retain full outputs until the clock stops. No probes on measured calls.
    expected = [2, 1006] if case == "repeat" else [1006, 1005]
    address = bank[5]
    check(state.keys.size(1) * 16 == PREFIX and pages.tolist() == [[expected]]
          and address.valid.all() and address.ids.flatten().tolist()
          == prefix.view(-1, 16)[expected].flatten().tolist()
          and y[0, 0, :ACCEPT].tolist() == list(forced)
          and all(z.shape == (1, net.cfg.text_vocab) for z in scores), "wrong work or pages")
    mark = signature((plan, pages, *address, *scores, *greedy, y))
    times = {}
    for key, clock in zip(CLOCKS, zip(start, ready, prepared, first, end, strict=True), strict=True):
        times[key] = [b - a for a, b in zip(clock[:-1], clock[1:], strict=True)]
    return mark, times


def controls(models, prefix, forced, case):
    out = {}
    for key, rounds in ROUNDS.items():
        signatures = []
        for net, explicit in ((models[key], None), (models["L"], rounds)):
            with meter(net) as count:
                mark, _ = request(net, prefix, forced, case, counts=count, rounds=explicit)
                check(count["reader"] == 1 and count["query"] == rounds, "wrong query count")
            signatures.append(mark)
        check(signatures[0] == signatures[1], "diagnostic replay changed outputs")
        out[key] = dict(signature=signatures[0], explicit=signatures[1],
                        prefill_queries=0, queries=rounds, readers=1)
    return out


def collect(root):
    check(torch.get_num_threads() == torch.get_num_interop_threads() == 1
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "single-thread CPU only")
    ident = provenance()
    live = authenticated(root, ident)
    models = dict(L=live, S=as_single(live))
    prompts = {}
    for name in CASES:
        x, y = fixture(name)
        prompts[name] = (torch.tensor([x], dtype=torch.long, device="cpu"), tuple(y))
    pairs = []
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        audits = {n: controls(models, *prompts[n], n) for n in CASES}
        for n, keys in ORDERS:
            runs = []
            for key in keys:
                sig, times = request(models[key], *prompts[n], n)
                check(sig == audits[n][key]["signature"], "warmup signature drift")
                runs.append(dict(key=key, signature=sig, **times))
            pairs.append(dict(case=n, runs=runs))
            print(f"verified pair {len(pairs)}/{len(ORDERS)}", file=sys.stderr, flush=True)
    return verify(dict(identity=ident, runtime=dict(python=sys.version.split()[0],
                       torch=str(torch.__version__), cpu_capability=torch.backends.cpu.get_cpu_capability()),
                       controls=audits, pairs=pairs, summary=summarize(pairs)))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(collect(p.parse_args().root), sort_keys=True, indent=2, allow_nan=False))
