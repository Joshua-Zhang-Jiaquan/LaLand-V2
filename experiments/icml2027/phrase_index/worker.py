"""Independent, resumable synthetic retrieval replay. No natural examples required."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

from . import measure, panel, reader
from .reader import ARMS, CONTEXTS, need

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DESIGN = "6051d8b9da63554ff370bdf2e4f57b49b1c0dba9dd4746785d47242b7c7bccea"
COMMITMENTS = "10470f0715cf11750c6be6941e875e3f2d66fa703196f0e4f995ced2a83fd023"
FILES = {"__init__.py", "reader.py", "panel.py", "index.py", "oracle.py", "measure.py", "worker.py"}
OPTIONS = {"single": (11, False), "stream": (17, True)}


def code(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def digest(x):
    return sha256(code(x)).hexdigest()


def identity():
    from signature_dev import worker as earlier

    need(
        __debug__
        and (HERE / "DESIGN.md").is_file()
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN,
        "design",
    )
    raw = (HERE / "commitments.json").read_bytes()
    need(sha256(raw).hexdigest() == COMMITMENTS, "wrong extensions")
    expected = json.loads(raw)
    source, _, prior = earlier.identity("generation", earlier.GENERATION)
    baseline = measure.pinned()
    need(
        baseline["manifest_sha256"] == measure.base.PIN
        and baseline["selector_sha256"] == source["selector"],
        "parent selector identity",
    )
    paths = list(HERE.glob("*.py"))
    need({f.name for f in paths} == FILES, "unexpected implementation")
    paths.extend((HERE.parent / "layout_transfer").glob("*.py"))
    origins = set(paths)
    for name, module in tuple(sys.modules.items()):
        tokens = name.split(".")
        if tokens[0] in ("phrase_index", "layout_transfer") and module and "tests" not in tokens:
            need(Path(module.__file__).resolve() in origins, "mixed implementation")
    hashes = {str(f.relative_to(HERE.parent)): sha256(f.read_bytes()).hexdigest() for f in paths}
    spec = dict(
        version="synthetic-phrase-postings-v1",
        exploratory=True,
        scheduled_training=False,
        eligible_for_nomination=False,
        split="synthetic-development",
        device="cpu",
        design=DESIGN,
        commitments=COMMITMENTS,
        parent=measure.PARENT,
        family_manifest=measure.base.PIN,
        selector=source["selector"],
        gate=source["gate"],
        source_reader=earlier.p.digest(source),
        implementation=digest(hashes),
        arms=list(ARMS),
        contexts=list(CONTEXTS),
        families=16,
        prefixes=15120,
        method_outputs=60480,
    )
    return spec, source, prior, expected


def private(path):
    need(
        path is not None
        and path.resolve() == path
        and not path.is_relative_to(ROOT)
        and path.is_dir()
        and path.stat().st_uid == os.geteuid()
        and not stat.S_IMODE(path.stat().st_mode) & 0o077,
        "private directory required",
    )


def fresh(path, value):
    """Atomically publish one immutable link in the private result directory."""
    private(path.parent)
    raw = code(value)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)
    return sha256(raw).hexdigest()


def packets(out, source, mode, resume):
    """Authenticate a contiguous chain, including its pinned final family, before resuming."""
    private(out.parent)
    if resume is None:
        out.mkdir(mode=0o700)
    private(out)
    files = sorted(out.iterdir())
    need(
        (not files and resume is None or 1 <= len(files) <= 16 and resume is not None)
        and files == [out / f"family-{i:02d}.json" for i in range(len(files))],
        "unexpected replay extent",
    )
    last = None
    found = []
    for i, path in enumerate(files):
        need(
            path.resolve() == path
            and path.is_file()
            and path.stat().st_nlink == 1
            and path.stat().st_uid == os.geteuid()
            and not path.stat().st_mode & 0o077
            and 0 < path.stat().st_size < 2 << 20,
            "untrusted packet",
        )
        raw = path.read_bytes()
        item = json.loads(raw)
        need(
            item["source"] == source
            and item["family"] == i
            and item["mode"] == mode
            and item["previous"] == last
            and raw == code(item),
            "broken chain",
        )
        last = sha256(raw).hexdigest()
        found.append(item)
    need(last == resume, "unsealed resume")
    return found, last


def score(cases, frozen_pair, mode):
    batch, split = OPTIONS[mode]
    table, work = measure.new_table(), measure.work()
    proof = sha256()
    need(len(cases) == 315, "partial family")
    # Each method receives precisely the same context. No case metadata enters predict.
    for j, context in enumerate(CONTEXTS):
        for start in range(0, len(cases), batch):
            chunk = cases[start : start + batch]
            predictions = reader.predict([row[j] for row, _ in chunk], frozen_pair, split=split)
            for result, (_, label) in zip(predictions, chunk, strict=True):
                for answer in result.values():
                    route = answer.route
                    proof.update(
                        code(
                            (
                                route.postings,
                                route.candidates,
                                route.lexical,
                                route.bridge,
                                route.protected,
                                answer.use,
                                answer.ids,
                                answer.accept,
                            )
                        )
                    )
                measure.record(table, work, label, context, result)
    return dict(metrics=table, work=work, proof=proof.hexdigest())


def run(a):
    from signature_dev.worker import torch

    spec, source, prior, expected = identity()
    pin = digest(spec)
    if a.mode == "identity":
        print(pin, flush=True)
        return
    need(a.expected == pin, "wrong run")
    if a.mode == "manifest":
        need(panel.commitments() == expected, "different extension inputs")
        print(COMMITMENTS, flush=True)
        return
    need(
        a.selector and a.gate_a and a.gate_b and a.out is not None and a.out.resolve() == a.out,
        "incomplete fit or output",
    )
    rows, last = packets(a.out, pin, a.mode, a.resume)
    with torch.inference_mode():
        frozen_pair = reader.frozen(a, source, prior)
        for i, cases in enumerate(panel.families(expected)):
            if i < len(rows):
                del cases
                continue
            row = dict(
                source=pin,
                mode=a.mode,
                family=i,
                previous=last,
                **score(cases, frozen_pair, a.mode),
            )
            del cases
            last = fresh(a.out / f"family-{i:02d}.json", row)
            rows.append(row)
            print("sealed", i + 1, last, flush=True)
        need(len(rows) == 16 and identity()[0] == spec, "source drift or incomplete run")
        reader.frozen(a, source, prior)
    verified, end = packets(a.out, pin, a.mode, last)
    need(rows == verified and end == last, "journal disagreement")
    # Pin every nomination and decision across batch sizes without publishing individual IDs.
    result = dict(
        source=spec,
        proof=digest([f["proof"] for f in verified]),
        results=measure.summarize(verified),
    )
    print("complete", fresh(a.out / "summary.json", result), flush=True)


def main():
    os.umask(0o077)
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("mode", choices=("identity", "manifest", *OPTIONS))
    for k in ("out", "selector", "gate-a", "gate-b"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--resume")
    p.add_argument("--expected")
    run(p.parse_args())


if __name__ == "__main__":
    main()
