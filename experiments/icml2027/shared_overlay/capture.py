"""Retain unreduced CPU loss terms for the same 16 verified development documents."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from distant_sums import custody
from donor_65.members import require, read, sha
from qwen4b import PRIMARY
from shared_text import PANEL, TARGET, reader_restart, report, restart, score, texts
from shared_interruption import score as resumed
from window_gain import digest

HERE = Path(__file__).resolve().parent
PROTOCOL = "532b6cae524c0b4539129f346569da4a9f808cff257b59be533a9fcd28a86ab1"
ORIGINAL = "c6a9436941e478c3ffc02cf7dc67620b8566f0f8c6ab824e546f2ec8f73b4c76"
VARIANTS = {"Qwen": ("Qwen",), "F2": ("F2", "F2_off")}


class Terms(TorchFunctionMode):
    """Observe CE returns and assert exact alignment without replacing a model operation."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if func is F.cross_entropy:
            x, labels = args
            require(
                kwargs
                == dict(
                    weight=None,
                    size_average=None,
                    ignore_index=-100,
                    reduce=None,
                    reduction="none",
                    label_smoothing=0.0,
                )
                and x.ndim == 2
                and x.device.type == "cpu"
                and x.shape[:1] == labels.shape == out.shape
                and labels.dtype == torch.long
                and out.dtype == torch.float32,
                "unexpected output scoring operation",
            )
            self.rows.append((labels.detach().clone(), out.detach().clone()))
        return out

    def finish(self, model, seq, native):
        variants = VARIANTS[model]
        size = 32 if model == "Qwen" else 64
        require(
            len(self.rows) * size == TARGET * len(variants)
            and all(y.numel() == size for y, _ in self.rows),
            "incomplete CE calls",
        )
        result = {}
        for i, key in enumerate(variants):
            w = TARGET // size
            part = self.rows[w * i : w * (i + 1)]
            y, ce = (torch.cat(c) for c in zip(*part, strict=True))
            require(y.tolist() == list(seq[-TARGET:]), "shifted CE labels")
            mean = ce.double().mean().item() if key == "Qwen" else ce.mean().item()
            require(mean == native[key], "CE mean differs from native score")
            result[key] = ce.tolist()
        validate(result, native, model)
        return result


def validate(values, native, model):
    require(
        type(values) is dict and set(values) == set(native) == set(VARIANTS[model]),
        "invalid model outputs",
    )
    for key, terms in values.items():
        require(
            type(terms) is list
            and len(terms) == TARGET
            and all(type(t) is float for t in terms),
            "invalid suffix losses",
        )
        ce = torch.tensor(terms, dtype=torch.float32)
        require(
            ce.tolist() == terms
            and torch.isfinite(ce).all().item()
            and ce.min().item() >= 0,
            "invalid FP32 score",
        )
        mean = ce.double().mean().item() if key == "Qwen" else ce.mean().item()
        require(mean == native[key], "disagreement with the original document receipt")


def baseline(model, archive, sample):
    previous = read(HERE.parent / "shared_text/step-8834.json", resumed.EARLIER)[
        "reference"
    ]
    old = read(HERE.parent / "shared_interruption/paired-9728.json", ORIGINAL)
    require(
        sha(HERE / "DESIGN.md") == PROTOCOL
        and torch.get_num_threads() == 1
        and previous["panel"] == old["panel"] == PANEL
        and old["split"] == previous["split"] == "development"
        and old["step"] == 9728
        and old["reference"] == previous["receipt"]
        and previous["registration"]["info"]["model"] == PRIMARY,
        "changed model or panel",
    )
    if model == "Qwen":
        reg = previous["registration"]
        pin = old["reference"]
        rows, check = restart.collect(
            archive / "verifiedref-4b", reg, sample, None, pin
        )
        require(
            all(previous[k] == v for k, v in report(rows).items()),
            "reference summary changed",
        )
        native = [dict(Qwen=v) for _, v in rows]
    else:
        require(model == "F2", "unregistered reader")
        reg = resumed.registration("F2")
        pin = old["receipts"]["F2"]
        rows, check = reader_restart.recover(
            archive / "shared-F2-9728", reg, sample, None, pin
        )
        native = [dict(F2=v["nll"], F2_off=v["head_off_nll"]) for _, v in rows]
    require(check == pin and len(native) == 16, "changed prior receipt")
    header = dict(
        version=1,
        model=model,
        panel=PANEL,
        protocol=PROTOCOL,
        capture=sha(HERE / "capture.py"),
        original=ORIGINAL,
        binding=digest(reg),
        receipt=pin,
        threads=1,
        precision="fp32 terms, cpu bf16 scoring",
    )
    return header, native, reg


def load(model, reg, primary, checkpoint):
    if model == "Qwen":
        require(checkpoint is None, "extra model input")
        net, head, info = score.reference(primary, PRIMARY)
        require(
            restart.registration(info) == reg and not net.training,
            "unmatched reference",
        )

        def compute(seq):
            return dict(Qwen=score.score_one(net, head, seq))

    else:
        require(checkpoint is not None, "reader checkpoint missing")
        identity = reg["identity"]
        net, found = reader_restart.load(checkpoint, identity["checkpoint"], 65536)
        require(
            found == identity
            and net.cfg.decoder == "ar"
            and not net.training
            and sum(p.numel() for p in net.parameters()) == reg["parameters"],
            "unmatched frozen reader",
        )

        def compute(seq):
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                row = reader_restart.scoring.score_suffix(
                    net, torch.tensor([seq], dtype=torch.long), head_off=True
                )[0]
            return dict(F2=row["nll"], F2_off=row["head_off_nll"])

    return compute


def collect(
    model,
    sample,
    archive,
    folder,
    receipt=None,
    write=False,
    primary=None,
    checkpoint=None,
):
    header, native, reg = baseline(model, archive, sample)
    if write:
        folder.mkdir(mode=0o700, exist_ok=True)
        require(
            folder.is_dir()
            and not folder.is_symlink()
            and (folder.stat().st_mode & 0o077) == 0,
            "expected a private output folder",
        )
        if not (folder / "bind.json").exists():
            require(
                receipt is None and not any(folder.iterdir()), "unbound private output"
            )
            custody.emit(folder / "bind.json", header)
    else:
        require(
            receipt is not None and primary is None and checkpoint is None,
            "missing replay pin",
        )
    prior, chain = restart.read_prefix(folder, receipt)
    require(
        prior[0] == header and (write or len(prior) == 17),
        "wrong trace binding or incomplete replay",
    )
    compute = None
    output = {key: [] for key in VARIANTS[model]}
    for i, ((meta, seq), scalar) in enumerate(zip(sample, native, strict=True), 1):
        identity = digest([header, meta, i])
        if i < len(prior):
            row = prior[i]
            require(
                set(row) == {"identity", "losses"} and row["identity"] == identity,
                "wrong document",
            )
        else:
            require(write, "unexpected inference during replay")
            if compute is None:
                compute = load(model, reg, primary, checkpoint)
            with Terms() as terms:
                live = compute(seq)
            require(live == scalar, "model output differs from historical receipt")
            row = dict(identity=identity, losses=terms.finish(model, seq, live))
        validate(row["losses"], scalar, model)
        if i >= len(prior):
            path = folder / restart.NAMES[i]
            custody.emit(path, row)
            require(custody.consume(chain, path) == row, "write verification failed")
            print(
                i, "verified receipt=" + chain.hexdigest(), file=sys.stderr, flush=True
            )
        for key, values in row["losses"].items():
            output[key].append(values)
    require(write or chain.hexdigest() == receipt, "receipt changed")
    return (
        {k: np.array(v, dtype=np.float64) for k, v in output.items()},
        native,
        chain.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "primary", "base", "archive", "folder"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--receipt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    panel = texts(args.pilot, args.primary, args.base)
    print(
        collect(
            args.model,
            panel,
            args.archive,
            args.folder,
            args.receipt,
            True,
            args.primary,
            args.checkpoint,
        )[-1]
    )
