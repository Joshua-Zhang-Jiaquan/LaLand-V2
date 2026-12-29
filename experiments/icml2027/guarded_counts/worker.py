"""Replay both fixed training releases. Require two private runs and independent loss checks."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

from copy_calibration import fit
from prefix_counts import worker as precursor
from prefix_counts.counter import need
from signature_gate import packets as previous, trial

from . import packets, score

HERE = Path(__file__).resolve().parent
FILES = ("__init__.py", "packets.py", "score.py", "worker.py")
PARENT = "c84ec52b14fd5f6a1d5a891565c048a4bc0a530ff8949291305c86abc4a4ba00"
EVIDENCE = "fb36caf8d1ecf769d1ab83a79b18f453a47d642aa69cc32ecd09915b2405f60b"
BINDING = "059252014fc81967e9419d16dac4d5e3a86c30950ccdd6c6bc49101072677b5e"


def identity():
    prior = precursor.identity()
    old = json.loads(previous.public(HERE.parent / "prefix_counts/evidence.json", EVIDENCE))
    binding = HERE.parent / "confirmation_training/binding.py"
    need(
        fit.digest(prior) == PARENT
        and old["source"] == prior
        and old["fit"]["fitted"] == {"counts": -1, "shuffle": 0}
        and old["consider_neural_check"] is False
        and fit.sha(binding) == BINDING
        and Path(packets.bind.__code__.co_filename).resolve() == binding,
        "wrong precursor or dependency",
    )
    packets.approved()
    for k, m in tuple(sys.modules.items()):
        if k.split(".")[0] == "guarded_counts" and "tests" not in k.split(".") and m is not None:
            path = Path(m.__file__).resolve()
            need(path.parent == HERE and path.name in FILES, "unrecognized scorer")
    need(HERE == previous.HERE.parent / "guarded_counts", "wrong package")
    return dict(
        protocol="guarded-copy-training-v1",
        implementation=fit.digest({k: fit.sha(HERE / k) for k in FILES}),
        binding=BINDING,
        precursor=PARENT,
        original_result=EVIDENCE,
        design=packets.DESIGN,
        gate=precursor.GATE,
        selector=fit.audit.ARTIFACT,
        inventory=previous.INVENTORY,
        packets={
            k: dict(release=pin, labels=n, seeds=[s, s + 1])
            for k, (_, pin, n, s) in packets.ROLES.items()
        },
        theta=-1,
        split="training",
        exploratory=True,
        eligible_for_nomination=False,
        neural_checkpoint=False,
    )


def frozen_gate(root, first, second):
    state, model, gate = trial.frozen(
        first, second, precursor.GATE, fit, previous.identity(fit), root
    )
    source = previous.ROOT / "results/icml2027/screens/signature-gate.json"
    prior = json.loads(previous.public(source, precursor.PRIOR))
    need(
        state["calibration"] == prior["calibration"]
        and state["totals"] == prior["fit"]
        and state["manifest"] == previous.audit(root, fit, frozen=False),
        "earlier fit changed",
    )
    return model, gate


def replay(args, source, root, reader):
    model, gate = frozen_gate(root, args.gate_a, args.gate_b)
    audit = packets.inventory(root, fit)
    print("verified five disjoint training packets", flush=True)
    results = {}
    for role in packets.ROLES:
        results[role] = dict(
            ordinary=score.ordinary(root, role, fit, reader),
            linked=score.linked(root, role, fit, reader, model, gate),
        )
    need(packets.inventory(root, fit) == audit, "changed training packet")
    frozen_gate(root, args.gate_a, args.gate_b)
    return dict(
        source=source,
        inventory=audit,
        results=results,
        four_negative_limits=score.favorable(results),
    )


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--identity", action="store_true")
    cli.add_argument("--expected")
    for arg in ("data", "selector", "gate-a", "gate-b", "out"):
        cli.add_argument("--" + arg, type=Path)
    args = cli.parse_args()
    source = identity()
    if args.identity:
        print(fit.digest(source))
        return
    out = args.out
    need(
        args.expected == fit.digest(source)
        and all(
            p and p.is_absolute() and p == p.resolve()
            for p in (args.data, args.selector, args.gate_a, args.gate_b, out)
        ),
        "verified private inputs and source required",
    )
    root = fit.source._root(args.data)
    need(
        fit.sha(args.selector) == fit.audit.ARTIFACT
        and not out.exists()
        and not out.is_symlink()
        and not out.is_relative_to(root)
        and not out.is_relative_to(previous.ROOT)
        and out.parent.is_dir()
        and not out.parent.stat().st_mode & 0o077
        and out.parent.stat().st_uid == os.geteuid(),
        "unapproved reader or output",
    )
    reader = fit.mix.Frozen(args.selector)
    with fit.torch.inference_mode(), fit.torch.autocast("cpu", enabled=False):
        value = replay(args, source, root, reader)
    need(identity() == source and fit.sha(args.selector) == fit.audit.ARTIFACT, "source drift")
    print("independent receipt", fit.exclusive(out, value), flush=True)


if __name__ == "__main__":
    main()
