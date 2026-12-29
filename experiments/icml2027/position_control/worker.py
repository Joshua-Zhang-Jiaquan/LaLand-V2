"""Training-only replay of one fixed packet. No route, model, or threshold search."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from copy_calibration import fit
from signature_gate import packets, summary, trial
from signature_gate.core import require
from . import counts, measure

HERE = Path(__file__).resolve().parent
DESIGN = "0663a51bd2b9602c7b5b852ec2b0294db62f213c35870d6fd6f338adbee49371"
ORIGINAL = "2edc5a4d59dcfa3e79c4f9da8cf9c77dd6d7db6235d56f22238ca1baf2aad47e"
FITTED = "ce5626712e5b95b8c7bb80e7477670773b291acf5100cfd63727fb6272ef32bf"
FROZEN = "3a9321506709bb0f9a810d07c0c0f60271f63c9a96808ff1eadc6c0a1a713c71"
MODULES = ("__init__.py", "worker.py", "views.py", "counts.py", "measure.py", "witness.py")


def source():
    require(
        __debug__
        and fit.torch.get_num_threads() == 1
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not fit.torch.cuda.is_initialized(),
        "CPU only",
    )
    require(fit.sha(HERE / "DESIGN.md") == DESIGN, "design changed")
    previous = packets.identity(fit)
    require(fit.digest(previous) == FROZEN, "prior experiment changed")
    for key, module in tuple(sys.modules.items()):
        if (
            key.split(".")[0] == "position_control"
            and "tests" not in key.split(".")
            and module is not None
        ):
            path = Path(module.__file__).resolve()
            require(path.parent == HERE and path.name in MODULES, "mixed study modules")
    files = {n: sha256((HERE / n).read_bytes()).hexdigest() for n in MODULES}
    return (
        dict(
            protocol="fixed-address-placement-training-v1",
            design=DESIGN,
            implementation=fit.digest(files),
            previous=FROZEN,
            fit=FITTED,
            original=ORIGINAL,
            device="cpu",
            torch=str(fit.torch.__version__),
            precision="fp32",
            split="training",
            exploratory=True,
            eligible_for_nomination=False,
            views=[0, 1, 2, 3],
            negative_control="bijective_id",
        ),
        previous,
    )


def compare(root, first, second, selector, identity):
    old = json.loads(
        packets.public(packets.ROOT / "results/icml2027/screens/signature-gate.json", ORIGINAL)
    )
    require(
        old["source"] == identity
        and old["private_fit_sha256"] == FITTED
        and old["split"] == "training",
        "wrong replay identity",
    )
    require(
        selector.resolve() == selector
        and selector.is_file()
        and fit.sha(selector) == fit.audit.ARTIFACT,
        "wrong support selector",
    )
    reader = fit.mix.Frozen(selector)
    state, model, gate = trial.frozen(first, second, FITTED, fit, identity, root)
    require(
        packets.audit(root, fit, frozen=False) == state["manifest"]
        and old["calibration"] == state["calibration"]
        and old["fit"] == state["totals"]
        and packets.audit(root, fit, frozen=True) == old["inventory"],
        "different roles or records",
    )
    records = []
    study = counts.Study()
    labels = 0
    for items in packets.linked(root, "out", fit):
        base, size = measure.batch(fit, reader, model, gate, items, study)
        records.extend(base)
        labels += size
        if len(records) % 4096 == 0:
            print("scored", len(records), flush=True)
    require(
        labels == old["labels"] == packets.label_total("out")
        and summary.answers(records) == old["linked"],
        "original comparison changed",
    )
    require(
        trial.frozen(first, second, FITTED, fit, identity, root)[0] == state
        and fit.sha(selector) == fit.audit.ARTIFACT,
        "fit or selector changed",
    )
    return dict(questions=len(records), labels=labels, **study.export())


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--identity", action="store_true")
    cli.add_argument("--expected")
    for arg in ("data", "first", "second", "selector", "out"):
        cli.add_argument("--" + arg, type=Path)
    args = cli.parse_args()
    current, previous = source()
    if args.identity:
        print(fit.digest(current))
        return
    require(
        args.expected == fit.digest(current)
        and all(
            x is not None and x.is_absolute()
            for x in (args.data, args.first, args.second, args.selector, args.out)
        ),
        "expected source and absolute paths",
    )
    root = fit.source._root(args.data)
    out = args.out
    require(
        out.resolve() == out
        and out.parent.is_dir()
        and not out.exists()
        and not out.is_symlink()
        and not out.is_relative_to(root)
        and not out.is_relative_to(packets.ROOT)
        and out.parent.stat().st_uid == os.geteuid()
        and not out.parent.stat().st_mode & 0o077,
        "need a new private result in an owner-only directory",
    )
    with fit.torch.inference_mode(), fit.torch.autocast("cpu", enabled=False):
        result = compare(root, args.first, args.second, args.selector, previous)
    require(source() == (current, previous), "source drift")
    print("aggregate", fit.exclusive(out, dict(source=current, results=result)), flush=True)


if __name__ == "__main__":
    main()
