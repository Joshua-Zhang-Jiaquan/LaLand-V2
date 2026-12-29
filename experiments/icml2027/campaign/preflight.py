"""Verify the two selected recipe manifests and exercise the frozen teacher on synthetic input."""

import argparse
from pathlib import Path
import torch
from ops.controller import read, digest, save, require
from analysis_dev.screens import ORIGIN, RELEASE
from training.config import Recipe, identity
from training.targets import load_teacher
from architecture.network import extract_teacher
from .matrix import TEACHER, TEACHER_DIGEST, experiment, qualification, catalog, check_objective
from .anchor import ANCHORS, compare


def check_teacher(teacher, ids):
    require(
        not teacher.training and all(not p.requires_grad for p in teacher.parameters()),
        "unfrozen teacher",
    )
    target = extract_teacher(teacher, ids)
    shifted = ids.clone()
    shifted[:, 32:] = (ids[:, 32:] + 1) % teacher.cfg.text_vocab
    other = extract_teacher(teacher, shifted)
    require(
        target.shape == (*ids.shape, teacher.cfg.d_model)
        and not target.requires_grad
        and torch.isfinite(target).all()
        and torch.isfinite(other).all(),
        "invalid hidden targets",
    )
    require(
        torch.equal(target[:, :32], other[:, :32])
        and not torch.equal(target[:, 32:], other[:, 32:]),
        "teacher block isolation or sensitivity",
    )
    return dict(
        synthetic_only=True,
        shape=list(target.shape),
        precision=str(target.dtype),
        finite=True,
        detached=True,
        first_block_invariant=True,
        changed_second_block=True,
    )


def catalog_check(root, selection, objective):
    sources = {}
    models = catalog(selection)
    seen = set()
    indices = {}
    teachers = []
    for name, expected in (("components", None), ("recurrent", selection)):
        folder = root / name
        manifest = read(folder / "index.json")
        expect = set(catalog()) if expected is None else set(models) - set(catalog())
        ids = {f"s{key}-s42" for key in expect}
        require(
            manifest["split"] == "development"
            and manifest["seed"] == 42
            and manifest["anchor"] == expected
            and manifest["selection_digest"] == digest(objective)
            and manifest["objective"] == check_objective(read(objective))
            and set(manifest["recipes"]) == set(manifest["counts"]) == ids
            and not seen.intersection(ids),
            "unregistered manifest",
        )
        for label in sorted(expect):
            spec = experiment(label, models[label], manifest["objective"])
            rid = spec["id"]
            path = folder / (rid + ".json")
            require(
                read(path) == spec
                and digest(path) == manifest["recipes"][rid]
                and qualification(spec) == manifest["counts"][rid],
                "recipe or shape drift",
            )
            cfg = Recipe(**spec["config"])
            if cfg.model not in sources:
                sources[cfg.model] = identity(cfg.model)
            if cfg.teacher_sha256 is not None:
                require(
                    cfg.teacher_sha256 == TEACHER_DIGEST and spec["teacher"] == TEACHER,
                    "unexpected teacher",
                )
                teachers.append(rid)
        seen |= ids
        indices[name] = digest(folder / "index.json")
    require(
        len(seen) == 32 and teachers == ["s23-latent-s42", "s24-latent-persistent-s42"], "inventory"
    )
    return dict(arms=len(seen), users=teachers, modules=sources, indices=indices)


def run(private):
    root = private / "screen"
    arms = {k: read(root / "reports" / f"s{k}-s42.json") for k in ANCHORS}
    decision = compare(arms)
    require(decision == read(root / "anchor.json"), "different selection")
    methods = catalog_check(root, decision["anchor"], root / "objective/objectives.json")
    require(
        digest(private / "release" / ORIGIN / "files.sha256") == RELEASE
        and all(
            r["source"] == methods["modules"]["research"] and r["receipt"]["release"] == RELEASE
            for r in arms.values()
        ),
        "unexpected research release",
    )
    path = private / TEACHER
    meta = read(path.with_suffix(".json"))
    require(
        meta["step"] == 128
        and meta["tokens"] == 67108864
        and meta["seed"] == 42
        and meta["recipe"]["model"] == "legacy_b"
        and meta["sha256"] == TEACHER_DIGEST,
        "teacher receipt",
    )
    cfg = Recipe(**read(root / "recurrent" / (methods["users"][0] + ".json"))["config"])
    with torch.device("meta"):
        student = cfg.build()
    teacher = load_teacher(path, cfg, student, torch.device("cpu"))
    ids = torch.randint(
        0, teacher.cfg.text_vocab, (2, 64), generator=torch.Generator().manual_seed(42)
    )
    trial = check_teacher(teacher, ids)
    return dict(
        split="development",
        anchor=decision["anchor"],
        release=RELEASE,
        **methods,
        teacher=dict(sha256=TEACHER_DIGEST, positions=meta["tokens"], hours=meta["hours"], **trial),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    save(args.out, run(args.private), exclusive=True)
