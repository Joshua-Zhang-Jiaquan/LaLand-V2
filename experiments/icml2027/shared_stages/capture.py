"""Private same-text measurements with one immutable receipt per document."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

import boundary_snapshot as boundaries
from distant_sums import custody
from donor_65.members import require, read, sha
from shared_interruption.score import EARLIER
from shared_overlay import capture as earlier
from shared_text import PANEL, reader_restart as original, restart, texts
from window_gain import digest

HERE = Path(__file__).resolve().parent
PLAN = "61ee203d5c20ca7d415b64493c69d73ecf7145045e631a2c8bc576df0cb38095"
ARMS = ("F1", "F2", "H1", "H2")
STEPS = {10882: 65536, 11394: 131072, 11650: 262144, 11778: 524288}
FIELDS = ("native", "pointer_off")


def identity(arm, step, row):
    require(
        arm in ARMS
        and type(step) is int
        and step in STEPS
        and row["version"] == "cycle-four-checkpoint-v1"
        and row["step"] == step
        and row["arm"] == arm
        and row["width"] == STEPS[step]
        and row["seed"] == 42
        and row["reported_gate"] is True
        and row["protocol"] == boundaries.PROTOCOL
        and row["positions"] == boundaries.positions(step)
        and row["previous"]
        == step - ({10882: 1928, 11394: 392, 11650: 136, 11778: 8}[step])
        and row["previous_checkpoint"] != row["checkpoint"]
        and all(boundaries.pin(row[k]) for k in ("checkpoint", "previous_checkpoint")),
        "wrong stage or unsuccessful boundary",
    )
    old = read(HERE.parent / "shared_text/step-8834.json", EARLIER)
    anchor = old["readers"][arm]["identity"]
    require(
        old["split"] == "development"
        and anchor["seed"] == 42
        and anchor["cycle"] == 4
        and anchor["arm"] == arm
        and anchor["source"] == boundaries.SOURCE
        and anchor["release"] == boundaries.RELEASE,
        "changed reader",
    )
    current = dict(
        anchor, step=step, checkpoint=row["checkpoint"], positions=row["positions"]
    )
    custody.validate(current, row["checkpoint"], 65536)
    return current


def config(arm, step, boundary):
    require(
        torch.get_num_threads() == 1 and sha(HERE / "DESIGN.md") == PLAN,
        "changed runtime or plan",
    )
    row = read(boundaries.HERE / "evidence" / f"{arm}-{step}.json", boundary)
    return dict(
        identity=identity(arm, step, row),
        boundary=boundary,
        plan=PLAN,
        panel=PANEL,
        split="development",
        text_parameters=200693283,
        seed=42,
        precision="cpu-bf16",
        torch=str(torch.__version__),
        implementation=digest(
            [
                custody.implementation(4),
                *[
                    sha(Path(p))
                    for p in (
                        __file__,
                        earlier.__file__,
                        original.__file__,
                        restart.__file__,
                        original.scoring.__file__,
                        texts.__code__.co_filename,
                        boundaries.__file__,
                    )
                ],
            ]
        ),
    )


def validate(frame):
    require(
        set(frame) == {"key", "native", "pointer_off", "means"}
        and set(frame["means"]) == set(FIELDS)
        and all(type(frame["means"][k]) is float for k in FIELDS),
        "wrong score fields",
    )
    # F2/F2_off are the names of the two 64-label CE streams in the earlier
    # hook. These aliases select a scoring layout only. The independently
    # checked checkpoint identity determines the reader.
    earlier.validate(
        {"F2": frame["native"], "F2_off": frame["pointer_off"]},
        {"F2": frame["means"]["native"], "F2_off": frame["means"]["pointer_off"]},
        "F2",
    )


def measure(net, key, seq):
    with (
        earlier.Terms() as trace,
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        values = original.scoring.score_suffix(
            net, torch.tensor([seq], dtype=torch.long), head_off=True
        )[0]
    means = dict(native=values["nll"], pointer_off=values["head_off_nll"])
    ce = trace.finish(
        "F2", seq, {"F2": means["native"], "F2_off": means["pointer_off"]}
    )
    return dict(key=key, means=means, native=ce["F2"], pointer_off=ce["F2_off"])


@torch.inference_mode()
def recover(sample, folder, header, pin, root=None):
    require(len(sample) == 16, "incomplete panel")
    if root is not None and not folder.exists():
        require(pin is None, "missing archived prefix")
        folder.mkdir(mode=0o700, parents=True)
        custody.emit(folder / "bind.json", header)
    prior, chain = restart.read_prefix(folder, pin)
    require(prior[0] == header, "different reader or panel")
    if root is None:
        require(len(prior) == 17 and pin == chain.hexdigest(), "unfinished measurement")
    net = None
    frames = []
    ident = header["identity"]
    for i, (meta, seq) in enumerate(sample, 1):
        key = digest([header, meta, i])
        if i < len(prior):
            frame = prior[i]
        else:
            require(root is not None, "no inference during replay")
            if net is None:
                name = boundaries.ident(
                    ident["arm"], ident["step"], ident["checkpoint"]
                )
                path = root / "results" / name / ("step-%06d.pt" % ident["step"])
                require(
                    path.is_file() and not path.is_symlink(), "missing frozen reader"
                )
                net, found = original.load(path, ident["checkpoint"], 65536)
                require(
                    found == ident
                    and not net.training
                    and net.cfg.decoder == "ar"
                    and sum(t.numel() for t in net.parameters())
                    == header["text_parameters"],
                    "different model",
                )
            frame = measure(net, key, seq)
        validate(frame)
        require(frame["key"] == key, "shifted document")
        if i >= len(prior):
            dest = folder / restart.NAMES[i]
            custody.emit(dest, frame)
            require(custody.consume(chain, dest) == frame, "changed receipt")
            print(
                i, "verified receipt=" + chain.hexdigest(), file=sys.stderr, flush=True
            )
        frames.append(frame)
    verified = chain.hexdigest()
    check, _ = restart.read_prefix(folder, verified)
    require(check == [header, *frames], "inconsistent archive")
    return (
        {k: np.asarray([f[k] for f in frames], dtype=np.float64) for k in FIELDS},
        [f["means"] for f in frames],
        verified,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "primary", "base", "folder"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--boundary", required=True)
    p.add_argument("--step", type=int, choices=STEPS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--receipt")
    a = p.parse_args()
    torch.set_num_threads(1)
    print(
        recover(
            texts(a.pilot, a.primary, a.base),
            a.folder,
            config(a.arm, a.step, a.boundary),
            a.receipt,
            a.root,
        )[-1]
    )
