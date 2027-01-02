"""Reproduce the matched comparison with only the prior CPU archive and ordinary IDs."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from short_report_262 import require

from . import BASES, EDIT, PATHS, header, parent, score, verify, wire


CORPUS = "abf298dfe16ef748b66dd60cc71ad63e889e5020eb203e6ea51182790dcb5abe"


def _load(p, limit):
    require(p.is_file() and not p.is_symlink() and p.stat().st_size <= limit,
            "missing or oversized archive")
    return p.read_bytes()


def _receipts(root, old):
    binding = _load(root / "binding.json", 1 << 20)
    require(sha256(binding).hexdigest() == old["bindings"] and old["replayed"] == 71,
            "wrong prior release")
    names = [f"change-{t:03d}" for t in EDIT] + [f"doc-{i:04d}" for i in range(64)]
    raw = [_load(root / name / "record.json", 1 << 20) for name in names]
    require(sha256(b"".join(sha256(v).digest() for v in raw)).hexdigest() == old["inputs"],
            "unmatched set of previous scores")
    return [json.loads(row) for row in raw[len(EDIT):]]


def _histories(file, old):
    x = np.load(BytesIO(_load(file, 16 << 20)), allow_pickle=False)
    require(x.dtype == np.int32 and x.shape == (4, 59, 16384)
            and x.min() >= 0 and x.max() < 248070, "different development inventory")
    require(sha256(x.astype("<u4").tobytes()).hexdigest() == CORPUS, "wrong development IDs")
    docs = [x[i % 4, i // 4].astype(np.uint32) for i in range(64)]
    panel = sha256(b"".join(sha256(v.astype("<u4").tobytes()).digest() for v in docs)).hexdigest()
    targets = sha256(b"".join(v[-256:].astype("<u4").tobytes() for v in docs)).hexdigest()
    require(old["panel_digest"] == panel and old["linked_targets"] == targets, "changed order")
    return docs


def _original(root, old, i, doc, receipt):
    require(receipt["index"] == i and receipt["pivot"] is None
            and receipt["input_digest"] == sha256(doc.astype("<u4").tobytes()).hexdigest()
            and receipt["binding"] == old["bindings"], "wrong record")
    data = _load(root / f"doc-{i:04d}" / "scores.npz", 1 << 20)
    require(sha256(data).hexdigest() == receipt["scored"], "changed scores")
    with np.load(BytesIO(data), allow_pickle=False) as arrays:
        require(len(arrays.files) == len(set(arrays.files)), "repeated field")
        return {base: arrays[base + ".loss"] for base in BASES}


def run(inventory, archive):
    source, old = header(), parent()
    require(source["model"] == "F2" and source["step"] == 11778 and source["seed"] == 42
            and source["mode"] == "development", "wrong experiment")
    rows = _receipts(archive, old)
    docs = _histories(inventory, old)
    receipts = sha256()
    results = []
    for i, (doc, record) in enumerate(zip(docs, rows, strict=True)):
        anchor = _original(archive, old, i, doc, record)
        inp = doc.copy()
        outcome = score.evaluate(doc, anchor, edits=i == 0)
        scores, work, errors = outcome
        require(np.array_equal(inp, doc), "changed input")
        result = sha256(bytes.fromhex(record["scored"]))
        for b in BASES:
            require(anchor[b].tobytes() == scores[b]["base"].tobytes(), "changed baseline")
            for mode in PATHS:
                result.update(scores[b][mode].astype("<f8").tobytes())
        result.update(wire((work, errors)))
        receipts.update(result.digest())
        results.append(outcome)
        if (i + 1) % 8 == 0:
            print(i + 1, "histories verified", file=sys.stderr, flush=True)
    require(source == header() and _receipts(archive, old) == rows, "source drift")
    witness = dict(receipts=receipts.hexdigest(), records=len(rows), replayed=len(results),
                   panel_digest=old["panel_digest"], linked_targets=old["linked_targets"])
    return verify.assemble(docs, results, witness)


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--inventory", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    sys.stdout.buffer.write(wire(run(**vars(cli.parse_args()))))
