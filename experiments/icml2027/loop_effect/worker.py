"""One immutable S21 checkpoint. No training, alternative reader or test-data interface."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
import torch.distributed as dist

from context_dev import score as context
from data import check, read, sha, PANEL, TOKENIZER
from evaluation import score_checkpoint as frozen, development as dev
from ops.controller import save
from shared_dev import protocol as p
from training import config

from . import scoring, statistics, view


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = "fd66bcdabe340f12996b75b377bc8a81b109dd2b0b663c077e64c69a8fd1a31a"
WEIGHTS = "41b6c70afca09808fa41629e0757094414f9860b2ddaff057bb9dc9f690cc486"
SIDE = "e5c0acf3a95b919bedaf7c66e75359f83c07da940142061a49b6a3cf89b84968"
TRAINER = "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284"
DESIGN = "651a576b9bb54e62b81bd4d852fd382a63888938fee8869daec59607ffa9c536"
PARTS = ("generation", "4096", "16384")
FILES = ("__init__.py", "scoring.py", "statistics.py", "view.py", "worker.py", "reproduce.py")


def identity(part):
    check(
        __debug__
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and not dist.is_initialized()
        and part in PARTS,
        "single thread CPU evaluation only",
    )
    endpoint = ROOT / "results/icml2027/screens/s21-local-s42.json"
    check(
        sha(endpoint) == MANIFEST and sha(HERE / "DESIGN.md") == DESIGN,
        "unregistered protocol or model",
    )
    model = read(endpoint)
    check(
        model["checkpoint"] == WEIGHTS
        and model["status"] == "complete"
        and model["seed"] == 42
        and model["step"] == 512
        and model["world"] == 8
        and model["split"] == "development"
        and model["positions"] == 268435456
        and model["params"] == 200198305
        and model["source"] == TRAINER
        and config.identity("research") == TRAINER,
        "unrecognized S21 endpoint",
    )
    check(
        view.ARMS == statistics.ARMS == ("bypass", "project", "one", "two")
        and tuple(context.DOMAINS) == statistics.DOMAINS
        and statistics.DRAWS == 10000
        and statistics.SEED == 20261230
        and tuple(scoring.LENGTHS) == (4096, 16384)
        and scoring.DIAGNOSTICS == statistics.RMS
        and PANEL == context.PANEL_PIN
        and TOKENIZER == context.TOKENIZER_PIN
        and p.COUNTS == dict(generation=72, text=128),
        "changed experiment",
    )
    for k, m in tuple(sys.modules.items()):
        if k.split(".")[0] == "loop_effect" and "tests" not in k.split(".") and m is not None:
            file = Path(m.__file__).resolve()
            check(file.parent == HERE and file.name in FILES, "mixed sources")
    external = (
        "shared_dev/protocol.py",
        "ops/controller.py",
        "evaluation/score_checkpoint.py",
        "context_dev/score.py",
        "evaluation/linked.py",
        "evaluation/inference.py",
        "evaluation/development.py",
        "evaluation/long_context.py",
    )
    check(
        Path(p.__file__).resolve() == HERE.parent / external[0]
        and Path(context.__file__).resolve() == HERE.parent / external[3],
        "wrong packet or context implementation",
    )
    kind = part if part == "generation" else "text"
    return dict(
        protocol="s21-fixed-state-development-v1",
        kind=kind,
        part=part,
        split="development",
        device="cpu",
        precision="bf16",
        scheduled_training=False,
        eligible_for_nomination=False,
        exploratory=True,
        step=512,
        seed=42,
        parameters=200198305,
        arms=list(view.ARMS),
        checkpoint=WEIGHTS,
        sidecar=SIDE,
        trainer=TRAINER,
        endpoint=MANIFEST,
        design=DESIGN,
        implementation=p.digest({k: sha(HERE / k) for k in FILES}),
        dependencies=p.digest({k: sha(HERE.parent / k) for k in external}),
        evaluator=frozen.source_id(),
        panel=PANEL,
        tokenizer=TOKENIZER,
        bootstrap_seed=statistics.SEED,
        draws=statistics.DRAWS,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )


def approved(path):
    check(
        path.is_file()
        and path.suffix == ".pt"
        and path == path.resolve()
        and not path.with_suffix(".json").is_symlink()
        and sha(path.with_suffix(".json")) == SIDE,
        "wrong checkpoint receipt",
    )


def load(path, root):
    approved(path)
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
            arm="s21-local-s42",
            model="research",
            positions=268435456,
            step=512,
            seed=42,
            parameters=200198305,
            copy_dim=64,
            source=TRAINER,
            sha256=WEIGHTS,
            evaluator=frozen.source_id(),
        ),
        "release mismatch",
    )
    return model.requires_grad_(False)


def examples(root, kind):
    for index, (label, args) in enumerate(p.inputs(root, kind)):
        if label == "single":
            doc, d, j = args
            prompt, answer, pos = context.probes(doc[:16384], d, j)
            key = dict(
                domain=d,
                index=j,
                source=dev._digest(doc[:16384]),
                prompt=dev._digest(prompt),
                answer=dev._digest(answer),
                pos=int(pos),
            )
        else:
            key = p.key(label, args)
        yield dict(unit=index, label=label, key=key), args


def evaluate(model, part, label, args):
    if label == "linked":
        return scoring.document(model, *args)
    if label == "single":
        return scoring.single(model, args[0][:16384], *args[1:])
    check(label == "text" and part in PARTS[1:], "unregistered panel")
    return scoring.text(model, *args, int(part))


def match(row, stamp):
    check(
        set(row) == set(stamp) | {"result"}
        and p.canonical({k: row[k] for k in stamp}) == p.canonical(stamp),
        "row order or identity mismatch",
    )


def run(a, source):
    kind = source["kind"]
    part = source["part"]
    rows = p.payload(a.out, source, resume=a.resume)
    seconds = read(a.out / "progress.json")["seconds"] if a.resume else 0.0
    start = monotonic()
    model = load(a.checkpoint, a.data)
    pin = a.resume
    count = 0
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for stamp, args in examples(a.data, kind):
            index = stamp["unit"]
            count += 1
            if index < len(rows):
                match(rows[index], stamp)
                continue
            check(index == len(rows), "noncontiguous record")
            value = evaluate(model, part, stamp["label"], args)
            rows.append(dict(**stamp, result=value))
            pin = p.persist(a.out, source, rows, seconds + (monotonic() - start))
            print("sealed unit", len(rows), p.COUNTS[kind], pin, flush=True)
    approved(a.checkpoint)
    check(
        count == len(rows) == p.COUNTS[kind]
        and sha(a.checkpoint) == WEIGHTS
        and identity(part) == source,
        "inputs or code changed",
    )
    final = p.finish(a.out, source, pin)
    p.open_packet(a.out, source, final)
    print("complete", final, flush=True)


def restore(root, folder, source, pin):
    rows, seconds = p.open_packet(folder, source, pin)
    check(seconds > 0, "no duration")
    for row, (stamp, _) in zip(rows, examples(root, source["kind"]), strict=True):
        match(row, stamp)
    return rows


def merge(short, full):
    result = []
    for a, b in zip(short, full, strict=True):
        check(
            a["key"] == b["key"]
            and a["label"] == b["label"] == "text"
            and len(a["result"]) == len(b["result"]) == 2,
            "different text ordering",
        )
        for left, right in zip(a["result"], b["result"], strict=True):
            check(
                set(left) == {"domain", "index", "4096"}
                and set(right) == {"domain", "index", "16384"}
                and left["domain"] == right["domain"]
                and left["index"] == right["index"],
                "misaligned suffix",
            )
            result.append(dict(**left, **{"16384": right["16384"]}))
    return result


def analyze(data):
    if tuple(data) == ("generation",):
        rows = data["generation"]
        check([r["label"] for r in rows] == ["linked"] * 32 + ["single"] * 40, "wrong panel layout")
        return statistics.generation(
            [r["result"] for r in rows[:32]], [r["result"] for r in rows[32:]]
        )
    check(tuple(data) == PARTS[1:], "missing length")
    return statistics.text(merge(*data.values()))


def secure(folder):
    return (
        folder.is_absolute()
        and folder == folder.resolve()
        and not folder.is_relative_to(ROOT)
        and folder.is_dir()
        and folder.stat().st_uid == os.geteuid()
        and not folder.stat().st_mode & 0o077
    )


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("action", choices=("identity", "run", "review"))
    cli.add_argument("parts", choices=PARTS, nargs="+")
    for name in ("data", "out", "checkpoint"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--resume")
    cli.add_argument("--expected", nargs="+")
    cli.add_argument("--complete", nargs="+")
    cli.add_argument("--packets", nargs="+", type=Path)
    a = cli.parse_args()
    check(len(set(a.parts)) == len(a.parts), "repeated part")
    sources = {part: identity(part) for part in a.parts}
    pins = [p.digest(info) for info in sources.values()]
    if a.action == "identity":
        for tag, pin in zip(sources, pins, strict=True):
            print(tag, pin)
        return
    check(
        a.expected == pins
        and a.data
        and a.data.is_dir()
        and a.data == a.data.resolve()
        and a.out
        and a.out == a.out.resolve()
        and secure(a.out.parent)
        and not a.out.is_relative_to(a.data),
        "bad source, path or output protections",
    )
    if a.action == "run":
        check(
            len(a.parts) == 1
            and a.checkpoint
            and a.complete is None
            and a.packets is None
            and not a.out.is_relative_to(a.checkpoint.parent),
            "wrong run inputs",
        )
        approved(a.checkpoint)
        run(a, sources[a.parts[0]])
        return
    check(
        tuple(a.parts) in (PARTS[:1], PARTS[1:])
        and not a.checkpoint
        and not a.resume
        and a.packets
        and a.complete
        and len(a.packets) == len(a.complete) == len(a.parts)
        and all(secure(path) and not a.out.is_relative_to(path) for path in a.packets)
        and not a.out.exists(),
        "wrong review inputs",
    )
    data = {
        k: restore(a.data, path, sources[k], pin)
        for k, path, pin in zip(a.parts, a.packets, a.complete, strict=True)
    }
    summary = analyze(data)
    check({part: identity(part) for part in a.parts} == sources, "review source changed")
    result = dict(
        sources=sources, seals=dict(zip(a.parts, a.complete, strict=True)), results=summary
    )
    save(a.out, result, exclusive=True)
    check(read(a.out) == result, "review output drift")
    print("review", sha(a.out))


if __name__ == "__main__":
    main()
