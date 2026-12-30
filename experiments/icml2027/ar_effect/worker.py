"""Frozen flat-AR intervention and an independent native S29 text anchor."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from confirmation_training.binding import bind
from data import check, read, sha
from evaluation import score_checkpoint as frozen
from loop_effect import worker as original, statistics
from loop_results import generation
from shared_dev import protocol as p
from . import scoring, view, decomposition

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[2] / "results/icml2027/screens"
FILES = {"__init__.py", "view.py", "scoring.py", "worker.py", "decomposition.py", "reproduce.py"}
DESIGN = "51d0c95acced55d2065015f254340ad16a8f2ccbba9e77fc92131a3c03c8837f"
PARTS = ("generation", "4096", "16384", "base4096", "base16384")
S30 = dict(
    arm="s30-flat-ar-loop-s42",
    endpoint="d7b6b3a6b476cf4bc8a70cb19f5a27cf2fd93028bc1ce72afae9abcf7e419236",
    parameters=200198305,
    checkpoint="8f069328a0853a093d5a13997ab2c8e38029059b8a60909d9658c35f3b5cf815",
    sidecar="8153adfbedf37c51e0fbc6cab0447e302f29839c007823b88d847bc7de2a6d78",
)
S29 = dict(
    arm="s29-flat-ar-s42",
    endpoint="bfb9e89840bf59b53287ab25b50f0920b3e02ff6ef8ae90e6496878ccbea4ced",
    parameters=199690785,
    checkpoint="f35cde8b735cdb4f5ef6f4c569ad16198ff8d8a2ca7e3a20aed1efb613db51cd",
    sidecar="caa75adb90066830f53c358fd74af6e4e0fc53fec8b073877ce62dcd6654850a",
)


def identity(part):
    check(part in PARTS, "unregistered flat experiment")
    base = part.startswith("base")
    row = S29 if base else S30
    # The immutable S21 protocol checks the common training, development, data and
    # software fingerprints. No private S21 packet, case or checkpoint is opened.
    common = original.identity(part.removeprefix("base"))
    path = REPORTS / (row["arm"] + ".json")
    check(
        sha(path) == row["endpoint"]
        and sha(HERE / "DESIGN.md") == DESIGN
        and {q.name for q in HERE.glob("*.py")} == FILES
        and view.ARMS == statistics.ARMS == ("bypass", "project", "one", "two")
        and tuple(scoring.LENGTHS) == (4096, 16384)
        and scoring.DIAGNOSTICS == statistics.RMS,
        "unregistered flat source or model",
    )
    report = read(path)
    check(
        report["params"] == row["parameters"]
        and report["receipt"]["id"] == row["arm"]
        and report["checkpoint"] == row["checkpoint"]
        and report["status"] == "complete"
        and report["positions"] == 268435456
        and report["step"] == 512
        and report["seed"] == 42
        and report["world"] == 8
        and report["split"] == "development"
        and report["source"] == common["trainer"],
        "mismatched flat endpoint",
    )
    for key, module in tuple(sys.modules.items()):
        if (
            key.split(".")[0] == "ar_effect"
            and "tests" not in key.split(".")
            and module is not None
        ):
            f = Path(module.__file__).resolve()
            check(f.parent == HERE and f.name in FILES, "mixed flat sources")
    other = {
        "confirmation_training/binding.py": sys.modules[bind.__module__],
        "loop_results/generation.py": generation,
        "loop_effect/worker.py": original,
    }
    for key, module in other.items():
        check(Path(module.__file__).resolve() == HERE.parent / key, "dependency mismatch")
    return {
        **common,
        **row,
        "protocol": "flat-ar-depth-development-v1",
        "part": part,
        "arms": ["s29"] if base else list(view.ARMS),
        "design": DESIGN,
        "implementation": p.digest({name: sha(HERE / name) for name in FILES}),
        "dependencies": p.digest(
            {"common": common, **{key: sha(HERE.parent / key) for key in other}}
        ),
    }


def approved(path, source):
    bind(original.approved, SIDE=source["sidecar"])(path)


def load(path, root, source):
    approved(path, source)
    with TemporaryDirectory() as temp:
        dist.init_process_group(
            "gloo", init_method=(Path(temp) / "one").as_uri(), rank=0, world_size=1
        )
        try:
            model, info = frozen.load(path, root, torch.device("cpu"), 0)
        finally:
            dist.destroy_process_group()
    check(
        info
        == dict(
            arm=source["arm"],
            model="research",
            positions=268435456,
            step=512,
            seed=42,
            parameters=source["parameters"],
            copy_dim=64,
            source=source["trainer"],
            sha256=source["checkpoint"],
            evaluator=source["evaluator"],
        ),
        "flat release mismatch",
    )
    return model.requires_grad_(False)


def evaluate(model, part, label, args):
    if part.startswith("base"):
        check(label == "text", "S29 anchor is ordinary text only")
        return scoring.baseline(model, *args, int(part[4:]))
    return bind(original.evaluate, scoring=scoring)(model, part, label, args)


def run(args, source):
    check(identity(source["part"]) == source, "changed run reference")
    approved(args.checkpoint, source)
    entry = bind(
        original.run,
        identity=identity,
        evaluate=evaluate,
        examples=examples,
        approved=lambda path: approved(path, source),
        load=lambda path, root: load(path, root, source),
        WEIGHTS=source["checkpoint"],
    )
    return entry(args, source)


def examples(root, kind):
    for stamp, args in original.examples(root, kind):
        if stamp["label"] == "text":
            docs, d, j = args
            check(
                docs.shape == (2, 16384) and stamp["unit"] == d * 32 + j // 2 and j % 2 == 0,
                "wrong text roster or order",
            )
            key = dict(
                stamp["key"],
                suffix=original.dev._digest(docs[:, -256:]),
                short=original.dev._digest(docs[:, -4096:]),
            )
            stamp = dict(stamp, key=key)
        yield stamp, args


restore = bind(original.restore, examples=examples)


def transitions(rows):
    items = {
        "linked": [q for r in rows[:32] for q in r["result"]["answers"]],
        **{k: [r["result"][k] for r in rows[32:]] for k in ("intact", "removed")},
    }
    out = {}
    for k, queries in items.items():
        check(len(queries) == (512 if k == "linked" else 40), "missing AR generation")
        for q in queries:
            for arm in view.ARMS:
                r = q["scores"][arm]
                check(r["exact"] <= r["first"], "exact AR answer with wrong first token")
        out[k] = generation.count(queries)
    return out


def analyze(data):
    if tuple(data) == ("generation",):
        primary = original.analyze(data)
        return dict(**primary, transitions=transitions(data["generation"]))
    check(tuple(data) == PARTS[1:], "require four complete text packets")
    for index, group in enumerate(zip(*data.values(), strict=True)):
        check(
            all(
                r["unit"] == index and r["label"] == "text" and r["key"] == group[0]["key"]
                for r in group
            ),
            "mismatched paired documents or suffix",
        )
    s30 = original.merge(data["4096"], data["16384"])
    s29 = original.merge(data["base4096"], data["base16384"])
    return dict(**statistics.text(s30), decomposition=decomposition.analyze(s30, s29))


def initial_sidecar(path):
    """Both files are independently allowed. Enforce the selected arm before loading."""
    check(
        path.suffix == ".pt"
        and path.resolve() == path
        and path.is_file()
        and not path.with_suffix(".json").is_symlink()
        and sha(path.with_suffix(".json")) in (S30["sidecar"], S29["sidecar"]),
        "unregistered flat sidecar",
    )


def main():
    # Reuse the original packet CLI, ordered replay, private path and sealing checks.
    cli = bind(
        original.main,
        PARTS=PARTS,
        identity=identity,
        approved=initial_sidecar,
        run=run,
        restore=restore,
        analyze=analyze,
    )
    cli()


if __name__ == "__main__":
    main()
