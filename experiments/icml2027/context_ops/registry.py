"""Only the immutable, pre-finalist part of the development matrix is eligible."""

from campaign.matrix import catalog, experiment
from confirmation_ops import ledger
from confirmation_ops.mission import command, confined
from data import check
from ops import controller as ops
from training.config import Recipe

# The five endpoints already measured by score-context never run a second time.
GROUPS = {
    "decoder": (25, 26, 27, 28, 29, 30),
    "depth": (31, 32, 33),
    "reader": (8, 7, 9, 14, 15, 16),
    "memory": (10, 11, 12, 13, 18, 19, 20),
    "controls": (36, 34, 35, 37, 38),
}


# Separate performance study. It never contributes a second measurement to the five panels.
OBSERVERS = {**GROUPS, "suffix": (17, 21, 27, 28)}


# Independently verified GitHub endpoints from the screen receipts at 77a69f8.
SUFFIX_SOURCE = "a12f66bf1802b0ae21c3918fea3cf050995bf80c065aa5c65e3a0a533af40e8a"
SUFFIX_PINS = (
    "769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572",
    "41b6c70afca09808fa41629e0757094414f9860b2ddaff057bb9dc9f690cc486",
    "4385e6389f7fc91deadfddcc674c177554914865acc650c31e6fd16db95b3cf3",
    "b91c8f3fdad18925212ee24ce8df239d843d3aafbfa494d99c847ca78274b581",
)


def check_suffix(pins):
    from suffix_profile import protocol

    check(
        tuple(pins) == SUFFIX_PINS and protocol.source_id() == SUFFIX_SOURCE,
        "unregistered suffix weights or observer",
    )


def screens(group):
    check(group in OBSERVERS, "unregistered development group")
    models = catalog("17-lexical")
    models = {int(k[:2]): experiment(k, v, "a1r1-w5") for k, v in models.items()}
    return [models[k] for k in OBSERVERS[group]]


def specification(group):
    return dict(
        kind="score",
        phase="evaluate",
        minutes=90 if group == "suffix" else 45,
        id="context-" + group,
        checkpoints=[f"results/{s['id']}/step-000512.pt" for s in screens(group)],
        group=group,
    )


def endpoint(source, side, report):
    """Join three independent records before reading a checkpoint."""
    check(
        side["recipe"] == Recipe(**source["config"]).fixed() == report["recipe"]
        and side["recipe"]["id"] == source["id"]
        and side["sha256"] == report["checkpoint"]
        and side["source"] == report["source"]
        and side["step"] == report["step"] == 512
        and side["seed"] == report["seed"] == 42
        and side["tokens"] == report["positions"] == 268435456
        and side["world"] == report["world"] == 8
        and side.get("split", "development") == report["split"] == "development"
        and report["status"] == "complete",
        "wrong development endpoint",
    )


def bind(private, pilot, spec, *, on_worker=False):
    check(spec == specification(spec["group"]), "changed context job")
    out = confined(private, "results", spec["id"])
    check(not out.exists(), "output already exists")
    pins = {}
    for src, rel in zip(screens(spec["group"]), spec["checkpoints"], strict=True):
        work = confined(private, "ledger", src["id"], "001")
        ledger.complete(work)
        check(ops.read(work / "spec.json") == src, "not an original screen")
        ck = confined(private, rel, file=True)
        sidecar = confined(ck.parent, ck.with_suffix(".json").name, file=True)
        report = confined(private, "screen", "reports", src["id"] + ".json", file=True)
        side = ops.read(sidecar)
        endpoint(src, side, ops.read(report))
        check(
            side["release_sha256"] == ops.read(work / "manifest.json")["release"],
            "wrong source manifest",
        )
        pins[rel] = dict(
            checkpoint=side["sha256"], report=ops.digest(report), sidecar=ops.digest(sidecar)
        )
    if spec["group"] == "suffix":
        check_suffix(pins[name]["checkpoint"] for name in spec["checkpoints"])
    if not on_worker:
        check(
            ops.check_inputs(private, pilot, spec) == {k: v["checkpoint"] for k, v in pins.items()},
            "payload changed",
        )
    # The observer hashes the payload again before it deserializes any weights.
    names = spec["checkpoints"]
    return pins, command(
        [
            "suffix_profile" if spec["group"] == "suffix" else "context_dev",
            "--checkpoint",
            *(private / name for name in names),
            "--sha256",
            *(pins[name]["checkpoint"] for name in names),
            "--data",
            pilot,
            "--out",
            out,
        ]
    )
