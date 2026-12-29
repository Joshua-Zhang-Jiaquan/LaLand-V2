"""Pinned source and checkpoint inventories, private scores and public aggregates."""

from pathlib import Path

from data import check, sha
from evaluation import lexical as audit, route_replay as sealed, score_checkpoint as frozen
from training.config import identity
from bridge_probe import conditional
from . import VERSION, report

RELEASE = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"
TRAINER = "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284"
EVALUATOR = "72c1e50d31563ba765cad9c3c9259cd74110eef5908de6c918de10c3fb63e96c"
OBSERVER = "37f3d331175ad7f836dae75ee76b584f92fdf8bb3dff0ae5fdf5e3e9aae88ce8"
REPLAY = "e22d0117dbf77d4f178838aeef9c19069978a7f08acc12341727e5161eebfe7c"
PROPOSAL = {
    "__init__.py": "fd848a78c56fdce7f3ba21e72f00bc225bd8e59de42f531858b834361c8f2ce3",
    "index.py": "9085b97b235b024da420a0d1511aeb0c6fa5d04487b30da9e84f63062a64f834",
    "conditional.py": "27681a643aa383b21cada19c26e1fee512036c4cd5953eb0bd542bd4addcc92c",
}
CHECKPOINT = "769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572"
ARM = "s17-lexical-s42"
EXPECTED = dict(
    arm=ARM,
    model="research",
    positions=268435456,
    step=512,
    seed=42,
    parameters=199690785,
    copy_dim=64,
    source=TRAINER,
    sha256=CHECKPOINT,
    evaluator=EVALUATOR,
)
ARCH = dict(
    size="200m",
    memory="additive",
    retrieval="lexical",
    supervision="none",
    copy_dim=64,
    adjusted=True,
    correction="surviving",
    decoder="diffusion",
    hierarchy=True,
)


def sources():
    root = Path(__file__).resolve().parent
    other = Path(conditional.__file__).resolve().parent
    check(
        identity("research") == TRAINER
        and frozen.source_id() == EVALUATOR
        and audit.observer_id() == OBSERVER
        and sha(Path(sealed.__file__)) == REPLAY,
        "use the exact a721636 native release",
    )
    check(all(sha(other / k) == v for k, v in PROPOSAL.items()), "prefix selector source mismatch")
    return dict(
        release=RELEASE,
        trainer=TRAINER,
        evaluator=EVALUATOR,
        observer=OBSERVER,
        replay=REPLAY,
        protected=report.digest(PROPOSAL),
        reader=report.digest({p.name: sha(p) for p in sorted(root.glob("*.py"))}),
    )


def verify_sidecar(meta):
    recipe = meta["recipe"]
    check(
        meta["sha256"] == CHECKPOINT
        and meta["source"] == TRAINER
        and meta["step"] == 512
        and meta["tokens"] == 268435456
        and recipe["id"] == ARM
        and recipe["architecture"] == ARCH
        and recipe["router_weight"] == 0
        and recipe["model"] == "research"
        and recipe["seed"] == 42,
        "require the exact native lexical step-512 checkpoint",
    )


def publish(out, ident, private, worker, code):
    check(ident == EXPECTED, "wrong checkpoint identity")
    child = out / "000"
    child.mkdir()
    stats = report.summarize(private)
    public = dict(
        split="development",
        protocol=VERSION,
        exploratory=True,
        sources=code,
        checkpoint=ident,
        worker=worker,
        results=stats,
    )
    files = frozen._write(child, {"aggregate.json": public, "rows.json": private})
    frozen._complete(child, files)
    entry = dict(
        directory="000",
        checkpoint=ident,
        aggregate=files["aggregate.json"],
        complete=sha(child / "complete.json"),
        paired_inputs=stats["paired_inputs"],
    )
    index = dict(protocol=VERSION, split="development", sources=code, entries=[entry])
    files = frozen._write(out, {"index.json": index})
    files["000/complete.json"] = entry["complete"]
    frozen._complete(out, files)
    (out / "running").unlink()
    return sha(out / "complete.json")
