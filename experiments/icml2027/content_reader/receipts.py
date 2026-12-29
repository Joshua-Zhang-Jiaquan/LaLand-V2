"""Immutable identities and complete markers shared by worker and independent replay."""

from pathlib import Path

from data import check, sha
from evaluation import lexical as audit, route_replay, score_checkpoint as frozen
from .frozen import KERNEL_SHA256
from .report import VERSION, digest, hex_id, summarize

RELEASE = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"
TRAINER = "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284"
EVALUATOR = "72c1e50d31563ba765cad9c3c9259cd74110eef5908de6c918de10c3fb63e96c"
OBSERVER = "37f3d331175ad7f836dae75ee76b584f92fdf8bb3dff0ae5fdf5e3e9aae88ce8"
ROUTE_REPLAY = "e22d0117dbf77d4f178838aeef9c19069978a7f08acc12341727e5161eebfe7c"
ARMS = {"s08-pointer-s42": "exhaustive", "s14-index-s42": "indexed", "s17-lexical-s42": "lexical"}


def sources():
    root = Path(__file__).resolve().parent
    check(
        frozen.source_id() == EVALUATOR
        and audit.observer_id() == OBSERVER
        and sha(Path(route_replay.__file__)) == ROUTE_REPLAY
        and sha(root / "kernel.json") == KERNEL_SHA256,
        "wrong frozen observer or content reader",
    )
    return dict(
        release=RELEASE,
        evaluator=EVALUATOR,
        observer=OBSERVER,
        replay=ROUTE_REPLAY,
        kernel=KERNEL_SHA256,
        reader=digest({p.name: sha(p) for p in sorted(root.glob("*.py"))}),
    )


def validate(ident):
    check(
        ident["arm"] in ARMS
        and ARMS[ident["arm"]] == ident["retrieval"]
        and ident["model"] == "research"
        and ident["source"] == TRAINER
        and ident["evaluator"] == EVALUATOR
        and ident["copy_dim"] == 64
        and ident["parameters"] == 199690785
        and ident["seed"] == 42
        and ident["step"] == 512
        and ident["positions"] == 268435456
        and hex_id(ident["sha256"])
        and hex_id(ident["common_recipe"]),
        "expected the frozen 08, 14 or 17 checkpoint",
    )


def checkpoint(ident, method, recipe):
    expected = dict(
        size="200m",
        memory="additive",
        retrieval=method,
        supervision="none" if method == "lexical" else "evidence",
        copy_dim=64,
        adjusted=True,
        correction="surviving",
        decoder="diffusion",
        hierarchy=True,
    )
    check(
        recipe["id"] == ident["arm"]
        and recipe["architecture"] == expected
        and recipe["router_weight"] == (0.0 if method == "lexical" else 0.05)
        and recipe["seed"] == 42
        and recipe["model"] == "research",
        "unexpected route recipe",
    )
    common = {k: v for k, v in recipe.items() if k not in ("id", "architecture", "router_weight")}
    result = dict(ident, retrieval=method, common_recipe=digest(common))
    validate(result)
    return result


def publish(out, identity, private, worker, code):
    validate(identity)
    stats = summarize(private, identity["retrieval"])
    out.mkdir()
    public = dict(
        split="development",
        protocol=VERSION,
        sources=code,
        checkpoint=identity,
        worker=worker,
        results=stats,
    )
    files = frozen._write(out, {"aggregate.json": public, "rows.json": private})
    frozen._complete(out, files)
    return dict(
        directory=out.name,
        checkpoint=identity,
        aggregate=files["aggregate.json"],
        complete=sha(out / "complete.json"),
        paired_inputs=stats["paired_inputs"],
    )


def validate_entries(entries):
    check(
        1 <= len(entries) <= 3
        and len({x["checkpoint"]["arm"] for x in entries}) == len(entries)
        and len({x["checkpoint"]["sha256"] for x in entries}) == len(entries)
        and len({x["checkpoint"]["common_recipe"] for x in entries}) == 1
        and len({x["paired_inputs"] for x in entries}) == 1,
        "repeated or unmatched route runs",
    )
    for e in entries:
        validate(e["checkpoint"])


def seal(out, entries, code):
    validate_entries(entries)
    index = dict(split="development", protocol=VERSION, sources=code, entries=entries)
    files = frozen._write(out, {"index.json": index})
    files.update({f"{r['directory']}/complete.json": r["complete"] for r in entries})
    frozen._complete(out, files)
    (out / "running").unlink()
    return sha(out / "complete.json")
