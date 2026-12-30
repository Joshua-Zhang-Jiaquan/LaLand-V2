"""Authenticated, offline development analysis of two fixed lexical fallback rules."""

from argparse import ArgumentParser, Namespace
import math
import os
from pathlib import Path
import sys

import torch

from copy_calibration import fit, review
from data import check, sha
from route_switch import worker as parent
from shared_dev import protocol
from . import decisions, generation, text

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[2] / "results/icml2027/screens"
PINS = {
    "generation": "f1172c2b0ac746eb3e0d4e246f05d945c7ce29ca8d037739af6a54406b9a97c4",
    "text": "8c7af900d50d264003734efeff2410e919c7e561848bad4fdfbaec0d6d8b914b",
}
DESIGN = "ed1c1e615e3ea63647bc762dc0827fa7699d6ada59dea31c462f16e63bc5cb25"
STRESS = "86b8dffc96fa8b8e96c9039d6ab669eecd231c36a15c74b35dbd4b8d64f06c32"
FILES = {
    "__init__.py",
    "guard.py",
    "independent.py",
    "synthetic.py",
    "decisions.py",
    "generation.py",
    "text.py",
    "worker.py",
}


def identity(kind):
    check(
        kind in PINS
        and __debug__
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and torch.get_default_device().type == "cpu"
        and all(
            os.environ.get(k) == "1"
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        )
        and {f.name for f in HERE.glob("*.py")} == FILES
        and sha(HERE / "DESIGN.md") == DESIGN
        and sha(HERE / "synthetic.json") == STRESS,
        "different comparison",
    )
    for name, module in tuple(sys.modules.items()):
        if (
            name.split(".")[0] == "direct_match"
            and module is not None
            and "tests" not in name.split(".")
        ):
            q = Path(module.__file__).resolve()
            check(q.parent == HERE and q.name in FILES, "unexpected fallback module")
    original, lookup, paired, training = parent.identity(kind)
    receipt = review.pinned(REPORTS / f"joint-{kind}.json", PINS[kind])
    check(receipt["source"] == original, "different parent release")
    source = dict(
        version="s17-direct-match-v1",
        kind=kind,
        split="development",
        device="cpu",
        draws=10000,
        seed=20261229,
        scheduled_training=False,
        eligible_for_nomination=False,
        exploratory=True,
        checkpoint=original["checkpoint"],
        parent=PINS[kind],
        authenticated_routes=parent.PAIR[kind],
        synthetic=STRESS,
        design=DESIGN,
        implementation=protocol.digest({k: sha(HERE / k) for k in FILES}),
    )
    return source, original, receipt["results"], lookup, paired, training


def agree(current, original):
    for arm in ("lexical_neural", "joint"):
        a, b = (x["cells"][arm] for x in (current, original))
        check(
            abs(a["estimate"] - b["estimate"]) <= 1e-12
            and len(a["ci95"]) == len(b["ci95"]) == 2
            and all(
                math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
                for x, y in zip(a["ci95"], b["ci95"], strict=True)
            ),
            "different parent estimate",
        )


def reconcile(result, prior, kind):
    if kind == "generation":

        def check_group(x, y):
            check(
                x["documents"] == y["documents"]
                and x["queries"] == y["queries"]
                and x["metrics"].keys() == y["metrics"].keys(),
                "changed sample",
            )
            for key, value in x["metrics"].items():
                agree(value, y["metrics"][key])
            if "actions" in x["counts"]:
                check(
                    x["counts"]["actions"]["joint"] == y["counts"]["accepted"],
                    "changed joint actions",
                )

        check_group(result["linked"]["overall"], prior["linked"]["overall"])
        for k, v in result["single"].items():
            if k == "net_by_language":
                for d, value in v.items():
                    check_group(value, prior["single"][k][d])
            else:
                check_group(v, prior["single"][k])
        for d in result["strata"]["linked"]:
            for group in ("linked", "single"):
                for name, value in result["strata"][group][d].items():
                    check_group(value, prior["strata"][group][d][name])
    else:
        for n in ("4096", "16384"):
            check(
                result[n]["actions"]["joint"] == prior[n]["accepted_blocks"],
                "different activations",
            )
            agree(result[n]["full"], prior[n]["full"])
            for key, group in result[n]["domains"].items():
                agree(group, prior[n]["domains"][key])
        agree(result["short_minus_full"], prior["short_minus_full"])


def main():
    os.umask(0o077)
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("identity", "analyze"))
    parser.add_argument("kind", choices=tuple(PINS))
    parser.add_argument("--expected")
    for name in (
        "data",
        "native",
        "protected",
        "selector",
        "gate-a",
        "gate-b",
        "aggregate",
        "checkpoint",
    ):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    source, original, prior, lookup, paired, training = identity(args.kind)
    if args.mode == "identity":
        check(len(sys.argv) == 3, "identity only")
        print(args.kind, protocol.digest(source))
        return
    check(args.expected == protocol.digest(source), "different fallback implementation")
    parent_args = Namespace(
        **dict(
            vars(args),
            expected=protocol.digest(original),
            action="analyze",
            complete=None,
            resume=None,
            out=None,
        )
    )
    root = parent.preflight(parent_args, original)
    with torch.inference_mode():
        observer, a, b = parent.reproduce(parent_args, root, lookup, paired, training)
        print("verified lexical and protected parents", flush=True)
        execution = None
        if args.kind == "generation":
            flags = decisions.generation(root, observer, a, b)
            result = generation.apply(a, b, flags)
        else:
            flags = decisions.natural(root, observer, a, b)
            print("verified all 4096 text decisions", flush=True)
            blocks = text.Blocks(args.checkpoint, root, observer, a, b)
            result = text.apply(a, b, flags, blocks)
            execution = blocks.summary()
        reconcile(result, prior, args.kind)
        parent.verify_end(parent_args, original)
        check(source == identity(args.kind)[0], "changed implementation")
        record = dict(source=source, results=result, execution=execution)
        print("aggregate", fit.exclusive(args.aggregate, record), flush=True)


if __name__ == "__main__":
    main()
