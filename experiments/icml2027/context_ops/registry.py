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


def screens(group):
    check(group in GROUPS, "unregistered development group")
    models = catalog("17-lexical")
    models = {int(k[:2]): experiment(k, v, "a1r1-w5") for k, v in models.items()}
    return [models[k] for k in GROUPS[group]]


def specification(group):
    return dict(
        kind="score",
        phase="evaluate",
        minutes=45,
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
    if not on_worker:
        check(
            ops.check_inputs(private, pilot, spec) == {k: v["checkpoint"] for k, v in pins.items()},
            "payload changed",
        )
    # The observer hashes the payload again before it deserializes any weights.
    names = spec["checkpoints"]
    return pins, command(
        [
            "context_dev",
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
