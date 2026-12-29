"""Study entry. Build two independent FIT receipts before the unmodified OUT replay."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

from copy_calibration import fit
from signature_gate import packets, trial
from . import score
from .counter import need

HERE = Path(__file__).resolve().parent
DESIGN = "6ac8cf2e46df229cd10a88d4d0b9922bb7b87c8b1fae2e69f64b7a2b4f9036d4"
PRIOR = "2edc5a4d59dcfa3e79c4f9da8cf9c77dd6d7db6235d56f22238ca1baf2aad47e"
GATE = "ce5626712e5b95b8c7bb80e7477670773b291acf5100cfd63727fb6272ef32bf"
FILES = (
    "__init__.py",
    "address.py",
    "counter.py",
    "stream.py",
    "score.py",
    "worker.py",
    "scalar.py",
)


def identity():
    need(
        __debug__
        and fit.sha(HERE / "DESIGN.md") == DESIGN
        and fit.torch.get_num_threads() == 1
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not fit.torch.cuda.is_initialized(),
        "expected CPU and registered protocol",
    )
    for k, m in tuple(sys.modules.items()):
        if k.split(".")[0] == "prefix_counts" and "tests" not in k.split(".") and m is not None:
            filename = Path(m.__file__).resolve()
            need(filename.parent == HERE and filename.name in FILES, "mixed experiment source")
    previous = packets.identity(fit)
    need(
        fit.digest(previous) == "3a9321506709bb0f9a810d07c0c0f60271f63c9a96808ff1eadc6c0a1a713c71",
        "previous reader or training commitments changed",
    )
    return dict(
        protocol="external-prefix-counts-v1",
        implementation=fit.digest({k: fit.sha(HERE / k) for k in FILES}),
        design=DESIGN,
        prior=PRIOR,
        lookup_gate=GATE,
        previous=fit.digest(previous),
        theta=list(score.THETA),
        selector=fit.audit.ARTIFACT,
        torch=str(fit.torch.__version__),
        numpy=fit.np.__version__,
        width=16384,
        training_only=True,
        split="training",
        eligible_for_nomination=False,
        exploratory=True,
        neural_checkpoint=False,
    )


def owned(path, root):
    need(
        path.is_absolute()
        and path == path.resolve()
        and not path.is_relative_to(root)
        and not path.is_relative_to(packets.ROOT)
        and path.is_file()
        and 0 < path.stat().st_size < 1 << 20
        and path.stat().st_nlink == 1
        and path.stat().st_uid == os.geteuid()
        and not path.stat().st_mode & 0o077,
        "private FIT required",
    )


def frozen(root, a, b, pin, source):
    owned(a, root)
    owned(b, root)
    need(not a.samefile(b) and fit.sha(a) == pin == fit.sha(b), "separate identical FIT replays")
    raw = json.loads(a.read_bytes())
    need(
        set(raw) == {"source", "fit", "inventory"}
        and raw["source"] == source
        and raw["inventory"] == packets.audit(root, fit, frozen=False),
        "wrong FIT inputs",
    )
    picked = raw["fit"]["fitted"]
    scorecard = raw["fit"]["metrics"]
    need(
        set(picked) == {"counts", "shuffle"}
        and set(scorecard) == {score.BASE, *(v[0] for v in score.grid())},
        "incomplete grid",
    )
    for arm, theta in picked.items():
        options = [scorecard[f"{arm}_{i}"]["all"] for i in range(len(score.THETA))]
        need(
            fit.np.isfinite(options).all() and theta == score.THETA[options.index(min(options))],
            "selection changed",
        )
    return raw


def replay(args, root, source, reader):
    if args.phase == "fit":
        inventory = packets.audit(root, fit, frozen=False)
        result = score.lexical(root, "fit", fit, reader, score.grid())
        return dict(source=source, inventory=inventory, fit=score.select(result))

    receipt = frozen(root, args.first, args.second, args.pin, source)
    earlier = json.loads(
        packets.public(packets.ROOT / "results/icml2027/screens/signature-gate.json", PRIOR)
    )
    state, model, gate = trial.frozen(
        args.gate_a, args.gate_b, GATE, fit, packets.identity(fit), root
    )
    need(
        state["calibration"] == earlier["calibration"]
        and state["totals"] == earlier["fit"]
        and state["manifest"] == receipt["inventory"]
        and earlier["inventory"] == packets.audit(root, fit, frozen=True),
        "previous commitments",
    )
    options = score.fixed(receipt["fit"]["fitted"])
    text = score.ordinary(score.lexical(root, "out", fit, reader, options))
    answers = score.linked(root, fit, reader, options, model, gate, earlier)
    need(
        frozen(root, args.first, args.second, args.pin, source) == receipt
        and fit.sha(args.gate_a) == fit.sha(args.gate_b) == GATE,
        "fit drift",
    )
    return dict(
        source=source,
        fit_sha256=args.pin,
        fit=receipt["fit"],
        ordinary=text,
        linked=answers,
        consider_neural_check=score.eligible(text, answers),
    )


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("phase", choices=("identity", "fit", "score"))
    cli.add_argument("--expected")
    cli.add_argument("--pin")
    for k in ("data", "selector", "first", "second", "gate-a", "gate-b", "out"):
        cli.add_argument("--" + k, type=Path)
    args = cli.parse_args()
    source = identity()
    if args.phase == "identity":
        print(fit.digest(source))
        return
    need(
        args.expected == fit.digest(source)
        and all(x is not None and x.is_absolute() for x in (args.data, args.selector, args.out))
        and all(
            (x is None) == (args.phase == "fit")
            for x in (args.first, args.second, args.gate_a, args.gate_b, args.pin)
        ),
        "expected source and absolute paths for this phase",
    )
    root = fit.source._root(args.data)
    out = args.out
    need(
        out.resolve() == out
        and not out.exists()
        and not out.is_symlink()
        and not out.is_relative_to(root)
        and not out.is_relative_to(packets.ROOT)
        and out.parent.is_dir()
        and not out.parent.stat().st_mode & 0o077
        and out.parent.stat().st_uid == os.geteuid(),
        "owner-only external directory required",
    )
    need(
        args.selector == args.selector.resolve() and fit.sha(args.selector) == fit.audit.ARTIFACT,
        "wrong reader",
    )
    reader = fit.mix.Frozen(args.selector)
    with fit.torch.inference_mode(), fit.torch.autocast("cpu", enabled=False):
        report = replay(args, root, source, reader)
    need(source == identity() and fit.sha(args.selector) == fit.audit.ARTIFACT, "source drift")
    print("receipt", args.phase, fit.exclusive(out, report), flush=True)


if __name__ == "__main__":
    main()
