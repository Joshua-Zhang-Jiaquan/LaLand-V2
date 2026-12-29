"""Observe a frozen S17 bank. Emit only aggregate errors and workload counts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from analysis_dev.conditional_cpu import load_cpu
from evaluation import development as dev
from shared_dev import protocol as p

from .capture import compare
from .measure import Audit, require

HERE = Path(__file__).resolve().parent
DESIGN = "788c8d5445b0dff80807afac0953dc10c9cf64baa994fa76ccd41f1afe7a030c"
EARLIER = "b335667e5375508b7d390079750d090d4957f170fd3131351c6022e0f403c43b"
SOFTWARE = {
    "native": "87a3e0fea7620916c8a7823ba52391c6e2e5bfd44ae593cb666b48e5b1aa8c82",
    "protected": "3c4d7c853a5c0ac31a61d8a9a92f835d2ce86f1d732f68d13b45ab3f9eac46fa",
}
CHECKPOINT = "769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572"
GUARD = "278b9eebd75f8cf838acec5b5f7fd3452388b4bde3f7dcfb8597bab382827870"


def source():
    require(
        __debug__
        and torch.get_num_threads() == 1
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized(),
        "single CPU worker only",
    )
    require(
        sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN
        and sha256((HERE.parent / "value_check" / "reader.py").read_bytes()).hexdigest() == GUARD,
        "protocol or safety check changed",
    )
    require(
        all(p.digest(p.identity("text", r)) == v for r, v in SOFTWARE.items()), "different software"
    )
    files = {
        k: sha256((HERE / k).read_bytes()).hexdigest()
        for k in ("__init__.py", "worker.py", "measure.py", "capture.py", "reference.py")
    }
    return dict(
        design=DESIGN,
        software=SOFTWARE,
        earlier=EARLIER,
        checkpoint=CHECKPOINT,
        implementation=p.digest(files),
        diagnostic=GUARD,
        torch=str(torch.__version__),
        device="cpu",
        precision="bf16",
        split="development",
        exploratory=True,
        training=False,
    )


def inputs(root, earlier):
    def read(name, pin):
        f = earlier / name
        require(f.is_file() and not f.is_symlink(), "missing historical input")
        raw = f.read_bytes()
        require(sha256(raw).hexdigest() == pin, "changed historical input")
        return json.loads(raw)

    receipt = read("complete.json", EARLIER)
    original = read("private.json", receipt["hashes"]["private.json"])
    result = []
    for label, (docs, d, j) in p.inputs(root, "text"):
        if j != 0:
            continue
        require(label == "text" and d == len(result) and docs.shape == (2, 16384), "input order")
        for n in p.SIZES:
            for i, x in enumerate(docs):
                source = original[str(n)][d * 64 + i]
                require(
                    dev._digest(x[-n:]) == source["fingerprint"]
                    and dev._digest(x[-256:]) == source["suffix"],
                    "unmatched document",
                )
        result.append(torch.from_numpy(docs.astype("int64")))
    require(len(result) == 4, "incomplete batch")
    return result


@torch.inference_mode()
def run(model, panel):
    results = {}
    for n in p.SIZES:
        modes = {name: Audit() for name in ("packed", "native", "protected")}
        counts = Counter()
        for i, pair in enumerate(panel):
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                counts.update(compare(model, pair[:, -n:], modes))
            print("complete batches", n, i + 1, flush=True)
        require(
            counts["suffix_queries"] == 64
            and modes["native"].counts["queries"] == modes["protected"].counts["queries"] == 64
            and modes["packed"].counts["queries"] == 8 * n // 32,
            "incomplete read",
        )
        results[str(n)] = dict(routes=dict(counts), banks={k: v.report() for k, v in modes.items()})
    return results


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--identity", action="store_true")
    for flag in ("data", "checkpoint", "earlier", "out"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    version = source()
    if args.identity:
        print(p.digest(version))
        return
    dest = args.out
    require(
        p.digest(version) == args.expected
        and all(
            x is not None and x.is_absolute()
            for x in (args.checkpoint, args.data, args.earlier, dest)
        )
        and not dest.exists()
        and not dest.is_symlink(),
        "wrong source or output",
    )
    os.umask(0o077)
    panel = inputs(args.data, args.earlier)
    # Original load_cpu verifies the frozen receipt, checkpoint and exact configuration.
    model = load_cpu(args.checkpoint, args.data)
    result = run(model, panel)
    require(source() == version, "software changed")
    payload = dict(source=version, documents=8, results=result)
    with dest.open("x") as out:
        json.dump(payload, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print("aggregate", sha256(dest.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
