"""An independent, paired CPU BF16 development replay of the pinned lexical reader.

Runs with the PyTorch CPU RNG and kernels. Do not mix its observations with
the eight-H100 experiment. Raw arrays and document reports stay private.
"""

import argparse
from pathlib import Path
import os
import tempfile

import torch
import torch.distributed as dist
from data import read, sha, save, check
from conditional_reader import VERSION, panel, report, receipts, replay
from evaluation import score_checkpoint as frozen, linked, development as dev


def source():
    return dict(
        **receipts.sources(),
        cpu=sha(Path(__file__)),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        device="CPU",
        precision="bf16",
        protocol=VERSION,
        checkpoint=receipts.CHECKPOINT,
        split="development",
        exploratory=True,
    )


def load_cpu(path, root):
    receipts.verify_sidecar(read(path.with_suffix(".json")))
    check(not dist.is_initialized(), "use a fresh local process")
    with tempfile.TemporaryDirectory() as d:
        url = (Path(d) / "single").as_uri()
        dist.init_process_group(backend="gloo", init_method=url, rank=0, world_size=1)
        try:
            model, ident = frozen.load(path, root, torch.device("cpu"), 0)
        finally:
            dist.destroy_process_group()
    check(
        ident == receipts.EXPECTED and model.bos.device.type == "cpu", "unexpected frozen weights"
    )
    return model


def build(model, root):
    docs = []
    for meta, tokens, annotations in linked.documents(root, 0, 1):
        seed = 210000 + linked.LANGUAGES.index(meta["domain"]) * 10000 + meta["id"] * 100
        answers = panel.score_document(model, tokens, annotations, meta["task"], seed)
        docs.append(dict(meta, answers=answers))
        if len(docs) % 4 == 0:
            print("linked documents", len(docs), flush=True)
    trials = []
    inputs = dev.panel(root)
    for d in range(2):
        for j in range(20):
            trials.append(panel.single(model, inputs[d, j], d, j))
            if len(trials) % 4 == 0:
                print("single key documents", len(trials), flush=True)
    return report.ordered([dict(rank=0, world=1, linked=docs, single=trials)])


def verify(folder, root, pin):
    check(sha(folder / "complete.json") == pin, "receipt digest")
    receipt = read(folder / "complete.json")
    check(
        receipt["source"] == source()
        and receipt["files"]
        == {name: sha(folder / name) for name in ("private.json", "aggregate.json")},
        "source, environment or outputs changed",
    )
    raw = read(folder / "private.json")
    replay.verify_inputs(raw, root)
    result = dict(metadata=receipt["source"], results=report.summarize(raw))
    check(result == read(folder / "aggregate.json"), "aggregate mismatch")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--verify")
    args = cli.parse_args()
    os.umask(0o077)
    check(bool(args.checkpoint) != bool(args.verify), "choose exactly one mode")
    d = args.out
    if args.verify:
        verify(d, args.data, args.verify)
        print("verified CPU BF16 development scores", flush=True)
        return
    d.mkdir(mode=0o700, parents=True, exist_ok=False)
    code = source()
    model = load_cpu(args.checkpoint, args.data)
    print("verified CPU checkpoint", receipts.CHECKPOINT, flush=True)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        rows = build(model, args.data)
    check(source() == code, "changed source during replay")
    save(d / "private.json", rows)
    result = dict(metadata=code, results=report.summarize(rows))
    save(d / "aggregate.json", result)
    save(
        d / "complete.json",
        dict(
            source=code, files={name: sha(d / name) for name in ["private.json", "aggregate.json"]}
        ),
    )
    pin = sha(d / "complete.json")
    verify(d, args.data, pin)
    print("verified complete", pin, flush=True)


if __name__ == "__main__":
    main()
