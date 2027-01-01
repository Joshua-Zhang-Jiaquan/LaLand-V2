"""One tiny student. Keep all model and per-layout outputs in a private directory."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import torch

from confirmation_training.binding import bind
from equality_probe import run as base
from scattered_values import train, inventory, panel
from .layer import build, switch
from .preset import STUDENTS, BRANCHES, LIMIT, encode, need, pin, protocol, conditions


def message(line):
    print(line, file=sys.stderr, flush=True)


def write(target, data):
    tmp = target.with_suffix(".tmp")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, target)
    tmp.unlink()
    return sha256(data).hexdigest()


def read(target, digest):
    need(target.is_file() and target.resolve() == target and pin(digest)
         and not target.stat().st_mode & 0o077, "unsafe private study file")
    data = target.read_bytes()
    need(sha256(data).hexdigest() == digest, "changed private study file")
    return data


def fit(net, recipe, emit):
    order = []

    def training(fitting, i, length):
        need(fitting is True and i == len(order) and length == 640, "unexpected training order")
        order.append(i)
        return train(i)

    with torch.no_grad():
        net.eval()
        q = train(0)
        ref = base.model_for(recipe["arm"])
        ref.eval()
        z, hits = base.predict(net, q, "intact")
        original, pages = base.predict(ref, q, "intact")
        need(base.signature(ref) == recipe["initial"] and hits == pages and torch.equal(z, original),
             "different initial output")
    start = base.signature(net)
    trained = bind(base.fit, quartet=training)(net, emit)
    end = base.signature(net)
    need(order == list(range(192)) and end != start, "no complete fit")
    return dict(recipe=recipe, start=start, end=end, training=trained,
                parameters=sum(p.numel() for p in net.parameters()),
                extra=sum(p.numel() for p in net.pair.parameters()) if hasattr(net, "pair") else 0)


@torch.no_grad()
def probe(net, view, kind, emit):
    net.eval()
    records = []
    change = dict(future=0., permutation=0., no_memory=0.)
    mode = "intact" if kind in ("off", "marginal") else kind
    context = switch(net, kind) if mode != kind else nullcontext()
    with context:
        for i in range(12):
            row = []
            for j, t in enumerate(panel(i, view)):
                def predict(**kw):
                    return base.predict(net, t.q, mode, expected=t.pages, **kw)

                z, hits = predict()
                if i == j == 0 and kind == "intact":
                    future, fs = predict(future=True)
                    reverse, rs = predict(order=t.q.order[::-1])
                    need(fs == rs == hits, "future or order influenced selected addresses")
                    change.update(future=base.max_change(z, future),
                                  permutation=base.max_change(z, reverse))
                if mode == "no_memory":
                    diff = (z.amax(0) - z.amin(0)).max().item()
                    change[mode] = max(diff, change[mode])
                need(max(change.values()) <= LIMIT, "control failed")
                row.append(dict(digest=t.q.digest(), hits=hits, logits=z.tolist()))
            records.append(row)
            if not (i+1) % 6:
                emit(f"{view} {kind} {i+1}/12")
    return dict(view=view, kind=kind, change=change, rows=records)


def execute(arm, branch, folder, resume, emit=message):
    recipe = protocol(arm, branch)
    need(inventory() == recipe["panel"] and torch.get_num_threads() == 1, "data or CPU settings")
    net, witness = build(arm, branch)
    need(witness == recipe["initial"], "different common initialization")
    need(folder == folder.resolve(strict=True) and folder.is_dir()
         and not folder.stat().st_mode & 0o077, "use private absolute destination")
    p, q = folder/"fit.json", folder/"weights.pt"
    if resume is None:
        need(not any(folder.iterdir()), "expected empty study directory")
        state = fit(net, recipe, emit)
        blob = BytesIO()
        torch.save(net.state_dict(), blob)
        state["weights"] = write(q, blob.getvalue())
        resume = write(p, encode(state))
        emit("fit="+resume)
    state = json.loads(read(p, resume))
    need(state["recipe"] == recipe, "wrong checkpoint")
    sd = torch.load(BytesIO(read(q, state["weights"])), weights_only=True, map_location="cpu")
    net.load_state_dict(sd, strict=True)
    need(base.signature(net) == state["end"], "recovery changed a tensor")
    # Repeating evaluation never trusts a partially scored set.
    hashes = {}
    for view, kind in conditions(arm, branch):
        name = f"{view}-{kind}.json"
        data = encode(dict(fit=resume, **probe(net, view, kind, emit)))
        target = folder/name
        if target.exists():
            digest = sha256(data).hexdigest()
            need(read(target, digest) == data, "rerun changed observations")
        else:
            digest = write(target, data)
        hashes[name] = digest
    need(base.signature(net) == state["end"], "evaluation altered student")
    manifest = encode(dict(fit=resume, files=hashes))
    key = write(folder/"index.json", manifest)
    emit("receipt="+key)
    return key


if __name__ == "__main__":
    os.umask(0o077)
    ap = ArgumentParser(allow_abbrev=False)
    ap.add_argument("--arm", choices=STUDENTS, required=True)
    ap.add_argument("--branch", choices=BRANCHES, required=True)
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--resume")
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(execute(**vars(args)))
