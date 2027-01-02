"""Reconcile a frozen CPU prediction archive and current GPU screen before pairing."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from context_trial.report import PIN, check
from matched_screen import summarize as screen
from screen_ingest import PARENT, PANEL, TARGETS, NAMES, load
from . import render, summarize

ROOT = Path(__file__).resolve().parents[1]
READERS = ("contextual", "context_alternative", "calibrated")
REFERENCE = ROOT / "context_trial" / "result.json"
REPORT = ROOT.parents[1] / "results" / "icml2027" / "cycle-four" / "relay9-2048" / "summary.json"
PRIOR = "b734d1e35dd1bd9549e994d565fa8dddbf9ef52ab0c9c30c54693839ebc47e3c"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def pinned(path, pin):
    blob = path.read_bytes()
    require(sha256(blob).hexdigest() == pin, "artifact changed")
    return json.loads(blob)


def verify_base(meta, panel):
    require(panel.shape == (64, 16384) and panel.dtype == np.dtype("<u4")
            and sha256(panel.tobytes()).hexdigest() == PANEL
            and sha256(panel[:, -256:].tobytes()).hexdigest() == TARGETS == meta["target_hash"]
            and meta["checkpoint"] == PARENT, "unaligned training release and parent")


def read_row(node, path, document, meta, i, *, tokens=False):
    item = json.loads(node)
    require(item["index"] == i and item["net"] == PARENT
            and item["cut"] == sha256(document.tobytes()).hexdigest()
            and item["measure"] == meta["measurement"] and item["adapter"] == meta["adapter"],
            "wrong row, weights or evaluation version")
    blob = path.read_bytes()
    require(sha256(blob).hexdigest() == item["score"], "changed prediction record")
    output = {}
    with np.load(BytesIO(blob), allow_pickle=False) as f:
        for k in (*READERS, "native", "lookup4"):
            a, b = f[k + ".nll"], f[k + ".hit"]
            require(a.shape == b.shape == (256,) and a.dtype == np.float64
                    and b.dtype == np.bool_ and np.isfinite(a).all() and a.min() >= -1e-5,
                    "malformed next-token scores")
            if tokens:
                output[k] = (a, b)
            elif k != "lookup4":
                output[k] = (float(a.mean()), float(b.mean()))
    return output


def reference(folder, panel):
    meta = pinned(REFERENCE, PIN)
    r = check(meta)
    verify_base(meta, panel)
    seen = sha256()
    rows = []
    for i in range(64):
        root = folder / f"doc-{i:04d}"
        node = root.with_suffix(".json").read_bytes()
        seen.update(sha256(node).digest())
        rows.append(read_row(node, root.with_suffix(".npz"), panel[i], meta, i))
    require(seen.hexdigest() == meta["score_receipts"], "different source signatures")
    result = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    for k, a in result.items():
        require(abs(a[:, 0].mean() - r["nll"][k]) < 1e-12 and a[:, 1].mean() == r["accuracy"][k],
                "frozen score mismatch")
        for i, name in enumerate(("english", "chinese", "math", "qa")):
            d = meta["domains"][k][name]
            require(abs(a[i::4, 0].mean() - d["nll"]) < 1e-12
                    and a[i::4, 1].sum() * 256 == d["correct"], "incorrect domain assignment")
    return result


def parent_delta(gpu, cpu):
    """Compare initial native CPU/GPU document means without assuming identical precision."""
    require(cpu.shape == (64, 2) and gpu.shape == (64, 8), "bad parent panel")
    delta = gpu[:, [0, 5]] - cpu
    require(np.isfinite(delta).all(), "invalid parent numbers")
    delta[:, 1] *= 100.
    return {name: dict(mean=float(v.mean()), mean_absolute=float(abs(v).mean()),
                       maximum_absolute=float(abs(v).max()))
            for name, v in zip(("loss", "accuracy_pp"), delta.T, strict=True)}


def release(source, folder, step):
    require(type(step) is int and 2048 <= step <= 25344 and step % 256 == 0,
            "invalid shared step")
    panels, work = load(source, step)
    first = {k: {j: v for j, v in rows.items() if j <= 2048} for k, rows in panels.items()}
    prior = pinned(REPORT, PRIOR)
    require(screen(first) == prior["screen"], "different development results at 2048")
    with np.load(source / "src" / "development.npz", allow_pickle=False) as z:
        refs = reference(folder, z["development"])
    cpu = refs.pop("native")
    drift = {k: parent_delta(panels[k][0], cpu) for k in NAMES}
    now = {k: panels[k][step] for k in NAMES}
    paired = summarize(step, now, refs)
    record = dict(version=1, reference=PIN, initial_screen=PRIOR, work=work,
                  gpu_minus_cpu_parent=drift, pairs=paired)
    text = render(paired)
    return {"summary.json": json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n",
            "TABLES.md": text.rstrip() + "\n"}


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("screen", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    files = release(a.screen, a.predictions, a.step)
    a.out.mkdir(mode=0o700)
    for name, value in files.items():
        with (a.out / name).open("x") as f:
            f.write(value)
        print(sha256(value.encode()).hexdigest(), name)


if __name__ == "__main__":
    main()
