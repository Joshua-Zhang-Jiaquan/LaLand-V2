"""Run or review the S17 crossed read-only interventions on the pinned panel only."""

from argparse import ArgumentParser
import os
from pathlib import Path
import stat
import sys
from time import monotonic

import numpy as np
import torch

from analysis_dev.conditional_cpu import load_cpu
from conditional_reader import receipts
from data import check, read, sha, PANEL
from evaluate import DOMAINS
from evaluation import development as dev
from ops.controller import save
from shared_dev import protocol as p

from . import analysis, scoring


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = {"__init__.py", "analysis.py", "scoring.py", "state.py", "worker.py"}
STAT = ROOT / "results/icml2027/screens/shared-text.json"
PARENT = "d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0"
SPEC = "72ec05368de98adaa305cb7ce55400792575a2bc51c179ea76869e9883ff8a35"
SIDE = "c70d19785136c799ee87f608d0b98428bf0a36fcfbf579353b1e3c43ef5bdaa1"
WEIGHTS = "769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572"
ARMS = ("FF", "RF", "FR", "RR")
CUT = 768
BLOCKS = 8
TOLERANCE = 1e-7


def identity():
    check(
        __debug__
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized()
        and not torch.distributed.is_initialized(),
        "require a fresh single-thread CPU process",
    )
    check(
        sha(STAT) == PARENT and sha(HERE / "DESIGN.md") == SPEC and receipts.CHECKPOINT == WEIGHTS,
        "design, parent or weights changed",
    )
    public = read(STAT)
    parent = p.identity("text", "native")
    run = public["runs"]["native"]
    check(
        public["family"] == "text"
        and public["split"] == "development"
        and public["exploratory"] is True
        and public["scheduled_training"] is False
        and parent["software"] == public["source"]
        and p.digest(parent) == run["source_sha256"]
        and tuple(DOMAINS) == ("english", "chinese", "math", "qa")
        and p.COUNTS["text"] == 128
        and p.SIZES == (4096, 16384),
        "changed panel, parent source or scope",
    )
    check(set(x.name for x in HERE.glob("*.py")) == FILES, "unexpected sources")
    for name, mod in tuple(sys.modules.items()):
        if (
            name.split(".")[0] == "read_horizon"
            and mod is not None
            and "tests" not in name.split(".")
        ):
            path = Path(mod.__file__).resolve()
            check(path.parent == HERE and path.name in FILES, "mixed sources")
    return dict(
        protocol="s17-crossed-read-v1",
        checkpoint=WEIGHTS,
        sidecar=SIDE,
        device="cpu",
        precision="bf16",
        kind="text",
        eligible_for_nomination=False,
        exploratory=True,
        split="development",
        scheduled_training=False,
        source=p.digest({name: sha(HERE / name) for name in FILES}),
        parent=PARENT,
        parent_receipt=run["receipt"],
        parent_source=p.digest(parent),
        spec=SPEC,
        data=PANEL,
        domains=list(DOMAINS),
        ordered_arms=list(ARMS),
        start_page=CUT,
        documents=256,
        batches=128,
        suffix_tokens=256,
        seed=20261230,
        draws=10000,
        max_sum_error=TOLERANCE,
        numpy=np.__version__,
        torch=str(torch.__version__),
    )


def canonical(path):
    return path is not None and path.is_absolute() and path == path.resolve()


def private(path):
    check(
        canonical(path)
        and not path.is_relative_to(ROOT)
        and path.is_dir()
        and path.stat().st_uid == os.geteuid()
        and stat.S_IMODE(path.stat().st_mode) & 0o077 == 0,
        "private directory required",
    )


def parents(path, spec):
    private(path)
    old = p.identity("text", "native")
    check(p.digest(old) == spec["parent_source"], "unknown native protocol")
    rows, t = p.open_packet(path, old, spec["parent_receipt"])
    check(t == read(STAT)["runs"]["native"]["wall_seconds"], "changed native packet")
    return rows


def validate(root, out, parent, source):
    check(
        canonical(root)
        and root.is_dir()
        and canonical(out)
        and not out.is_relative_to(root)
        and not out.is_relative_to(parent)
        and not out.is_relative_to(ROOT)
        and not parent.is_relative_to(out),
        "invalid roots",
    )
    private(out.parent)
    return parents(parent, source)


def index(ref, length):
    data = ref["result"][str(length)]
    x = np.array([a["pairs"] for a in data])
    check(
        x.dtype.kind == "i"
        and x.shape == (2, 8, 2)
        and np.min(x) >= 0
        and np.all(x[:, :, 0] != x[:, :, 1])
        and np.all(x < (length // 16 - 16 + 2 * np.arange(8) - 1)[None, :, None]),
        "invalid lexical pair",
    )
    return x + (16384 - length) // 16


def sums(ref, length, name):
    value = np.array([r[name] for r in ref["result"][str(length)]])
    check(
        value.shape == (2,)
        and value.dtype == np.float64
        and np.isfinite(value).all()
        and (value > 0).all(),
        "invalid parent loss",
    )
    return value


def batches(root, refs):
    check(len(refs) == 128, "wrong cohort")
    for i, ((label, args), ref) in enumerate(zip(p.inputs(root, "text"), refs, strict=True)):
        docs, d, j = args
        key = p.key(label, args)
        check(
            label == ref["label"] == "text"
            and key == ref["key"]
            and i * 2 == d * 64 + j
            and docs.shape == (2, 16384),
            "changed case order",
        )
        for n in (4096, 16384):
            pair = ref["result"][str(n)]
            for doc, old in zip(docs, pair, strict=True):
                check(
                    dev._digest(doc[-n:]) == old["fingerprint"]
                    and dev._digest(doc[-256:]) == old["suffix"],
                    "parent suffix changed",
                )
        yield i, key, docs, ref


def geometry(ref):
    full = index(ref, 16384)
    short = index(ref, 4096)
    far = full < CUT
    changed = full != short
    check(np.all(changed[far]) and np.all(short >= CUT), "unexpected retained distant page")
    return full, short, far, changed


def compute(model, docs, ref):
    losses, full, short = scoring.score(model, docs)
    check(
        tuple(losses) == ARMS
        and all(
            x.dtype == torch.float64
            and x.shape == (2, 8, 32)
            and x.device.type == "cpu"
            and bool(torch.isfinite(x).all())
            and (x >= 0).all()
            for x in losses.values()
        ),
        "missing or invalid loss",
    )
    a, b, _, changed = geometry(ref)
    for output, expected in ((full, a), (short, b)):
        check(
            output.dtype == torch.long
            and output.device.type == "cpu"
            and np.array_equal(output.numpy(), expected),
            "chosen pages disagree with original",
        )
    same = torch.from_numpy(~changed.any(-1))
    for long, recent in (("FF", "FR"), ("RF", "RR")):
        check(torch.equal(losses[long][same], losses[recent][same]), "fixed pair loss changed")
    return dict(
        block_sums={k: v.sum(-1).tolist() for k, v in losses.items()},
        inactive=losses["FF"][:, :, 4:].sum((1, 2)).tolist(),
    )


def checked(item, ref):
    check(
        set(item) == {"block_sums", "inactive"} and set(item["block_sums"]) == set(ARMS),
        "unexpected measurements",
    )
    x = {k: np.asarray(item["block_sums"][k]) for k in ARMS}
    inactive = np.asarray(item["inactive"])
    check(
        inactive.shape == (2,)
        and inactive.dtype == np.float64
        and np.isfinite(inactive).all()
        and (inactive >= 0).all()
        and all(
            z.dtype == np.float64 and z.shape == (2, 8) and np.isfinite(z).all() and (z >= 0).all()
            for z in x.values()
        ),
        "invalid block measurements",
    )
    total = x["FF"].sum(1)
    err = float(np.abs(total - sums(ref, 16384, "native_nll")).max())
    quiet = float(np.abs(inactive - sums(ref, 16384, "inactive_nll")).max())
    check(max(err, quiet) <= TOLERANCE and (inactive <= total).all(), "failed native replay")
    _, _, far, changed = geometry(ref)
    mask = ~changed.any(-1)
    check(
        np.array_equal(x["FF"][mask], x["FR"][mask])
        and np.array_equal(x["RF"][mask], x["RR"][mask]),
        "unchanged page contrast",
    )
    return x, far, changed, err, quiet


def checkpoint(path):
    check(
        canonical(path)
        and path.is_file()
        and path.suffix == ".pt"
        and not path.with_suffix(".json").is_symlink()
        and sha(path.with_suffix(".json")) == SIDE,
        "wrong S17 sidecar",
    )
    receipts.verify_sidecar(read(path.with_suffix(".json")))


def run(a, source, refs):
    checkpoint(a.checkpoint)
    rows = p.payload(a.out, source, resume=a.resume)
    elapsed = read(a.out / "progress.json")["seconds"] if a.resume else 0.0
    model = load_cpu(a.checkpoint, a.data)
    start = monotonic()
    pin = a.resume
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, key, docs, ref in batches(a.data, refs):
            if i < len(rows):
                check(set(rows[i]) == {"key", "result"} and rows[i]["key"] == key, "resumed order")
                checked(rows[i]["result"], ref)
                continue
            check(len(rows) == i, "skipped batch")
            result = compute(model, docs, ref)
            checked(result, ref)
            rows.append(dict(key=key, result=result))
            pin = p.persist(a.out, source, rows, elapsed + monotonic() - start)
            print("sealed unit", len(rows), 128, pin, flush=True)
    del model
    checkpoint(a.checkpoint)
    check(
        sha(a.checkpoint) == WEIGHTS and source == identity() and refs == parents(a.parent, source),
        "input change",
    )
    end = p.finish(a.out, source, pin)
    p.open_packet(a.out, source, end)
    print("complete", end, flush=True)


def replay(a, source, refs):
    private(a.out)
    check(
        canonical(a.aggregate)
        and not a.aggregate.exists()
        and not any(a.aggregate.is_relative_to(x) for x in (a.data, ROOT, a.parent, a.out)),
        "new private aggregate required",
    )
    private(a.aggregate.parent)
    rows, seconds = p.open_packet(a.out, source, a.complete)
    check(seconds > 0 and len(rows) == 128, "missing replay")
    sums_by_cell = {k: [] for k in ARMS}
    s = []
    far = []
    changed = []
    errors = []
    for i, key, _, ref in batches(a.data, refs):
        row = rows[i]
        check(set(row) == {"key", "result"} and row["key"] == key, "wrong result identity")
        x, h, c, e, f = checked(row["result"], ref)
        for k in ARMS:
            sums_by_cell[k].append(x[k])
        s.append(sums(ref, 4096, "native_nll"))
        far.append(h)
        changed.append(c)
        errors.append((e, f))
    loss = {k: np.stack(v).reshape(4, 64, 8) for k, v in sums_by_cell.items()}
    small = np.stack(s).reshape(4, 64)
    distant = np.stack(far).reshape(4, 64, 8, 2)
    change = np.stack(changed).reshape(4, 64, 8, 2)
    expected = -read(STAT)["results"]["short_minus_full"]["cells"]["lexical_neural"]["estimate"]
    actual = float((loss["FF"].sum(-1) - small).mean() / 256)
    check(abs(actual - expected) < 1e-10, "different original cost")
    stats = analysis.summarize(loss, small, distant, change)
    check(
        stats["draws"] == 10000
        and stats["seed"] == 20261230
        and stats["primary"] == "FF_minus_RF"
        and abs(stats["overall"]["contrasts"]["FF_minus_S"]["estimate"] - actual) < 1e-12
        and source == identity()
        and refs == parents(a.parent, source)
        and rows == p.open_packet(a.out, source, a.complete)[0],
        "wrong contrast or changed input",
    )
    result = dict(
        source=source,
        receipt=a.complete,
        results=stats,
        checks=dict(
            documents=256,
            ordered_blocks=2048,
            matched_page_pairs=4096,
            unchanged_pairs=int((~change.any(-1)).sum()),
            tokens_per_arm=65536,
            max_total_error=float(np.max(errors, axis=0)[0]),
            max_inactive_error=float(np.max(errors, axis=0)[1]),
            parent_cost=expected,
        ),
    )
    save(a.aggregate, result, exclusive=True)
    print("aggregate", sha(a.aggregate), flush=True)


def main():
    os.umask(0o077)
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("identity", "preflight", "run", "review"))
    for k in ("data", "out", "parent", "checkpoint", "aggregate"):
        parser.add_argument("--" + k, type=Path)
    for k in ("expected", "resume", "complete"):
        parser.add_argument("--" + k)
    a = parser.parse_args()
    source = identity()
    if a.mode == "identity":
        print(p.digest(source), flush=True)
        return
    check(
        p.digest(source) == a.expected
        and (a.mode == "run" or a.resume is None)
        and ((a.mode == "review") == bool(a.complete) == bool(a.aggregate))
        and ((a.mode == "review") == (a.checkpoint is None)),
        "wrong source or execution mode",
    )
    refs = validate(a.data, a.out, a.parent, source)
    if a.mode == "preflight":
        checkpoint(a.checkpoint)
        for _, _, _, ref in batches(a.data, refs):
            geometry(ref)
            sums(ref, 4096, "native_nll")
            sums(ref, 16384, "native_nll")
            sums(ref, 16384, "inactive_nll")
        print("verified", len(refs), "paired batches", flush=True)
    elif a.mode == "run":
        run(a, source, refs)
    else:
        replay(a, source, refs)


if __name__ == "__main__":
    main()
