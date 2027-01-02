"""Authenticate two archived observations and detach the input material before scoring."""

from dataclasses import dataclass
import gc
from hashlib import sha256
from io import BytesIO
import json
from math import fsum
import os
from pathlib import Path
import sys

import numpy as np

from endpoint_correction import AUDIT, discrepancy, fingerprint, need
from endpoint_correction.stats import DOMAINS, SCORES
from . import BOUNDARY, ENDPOINT, SHARED, HERE, anchors

KEYS = tuple((domain, j) for domain in DOMAINS for j in range(64))


def historical():
    import historical_reader as reader
    import cycle_four

    need(
        sys.flags.safe_path
        and sys.dont_write_bytecode
        and os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and os.getenv("TOKENIZERS_PARALLELISM") == "false"
        and all(
            os.getenv(k) == "1"
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
            )
        ),
        "run under historical_reader.launch on one offline CPU thread",
    )
    files = json.loads(reader.checked(reader.HERE / "files.json", reader.REGISTERED))
    root = Path(cycle_four.__file__).resolve().parent
    need(
        root != reader.ROOT / "cycle_four"
        and set(files) == {p.name for p in root.iterdir() if p.suffix in (".py", ".sh")},
        "missing historical reader snapshot",
    )
    for name, pin in files.items():
        reader.checked(root / name, pin)
    import torch

    need(
        torch.get_num_threads() == 1 and not torch.is_autocast_enabled("cpu"),
        "one CPU thread outside autocast required",
    )
    return reader.REGISTERED


def _ordinary(raw, sources):
    need(len(raw) == len(sources) == len(KEYS), "wrong ordinary roster size")
    # Copy away from the source mapping. Keep only bytes-backed, read-only inputs.
    packed = BytesIO()
    for row in raw:
        need(row.dtype == np.dtype("<u4") and row.shape == (16384,), "wrong ordinary row")
        packed.write(row.tobytes())
    docs = np.frombuffer(packed.getvalue(), dtype="<u4").reshape(256, 16384)
    for key, row, source in zip(KEYS, docs, sources, strict=True):
        need(
            type(source["id"]) is int
            and (source["domain"], source["id"]) == key
            and source["source"] == sha256(row).hexdigest()
            and source["suffix"] == sha256(row[-256:]).hexdigest(),
            "wrong ordinary order or detached bytes",
        )
    return docs


def _shifted(docs, sample):
    need(len(sample) == 16, "incomplete independent observer")
    keys = []
    for i, (meta, seq) in enumerate(sample):
        d, j = DOMAINS.index(meta["domain"]), meta["id"]
        need(
            type(j) is int
            and 0 <= j < 64
            and d == i // 4
            and (not i % 4 or j > keys[-1][1])
            and len(seq) == 4096
            and all(type(x) is int and 0 <= x < 248044 for x in seq),
            "wrong shared order or token range",
        )
        doc = docs[64 * d + j]
        ids = np.asarray(seq, dtype="<u4")
        new = ids[-256:].tobytes()
        need(
            np.array_equal(doc[-3840:], ids[:-256])
            and sha256(new).hexdigest() == meta["suffix"]
            and sha256(doc[256:].tobytes() + new).hexdigest() == meta["source"],
            "shared observation must be shifted by exactly one suffix",
        )
        keys.append((meta["domain"], j))
    return tuple(keys)


def _means(rows, sources, report):
    for width in ("short", "long"):
        for mode in SCORES:
            v = [r[width][mode] for r in rows]
            expected = report["summary"]["losses"][width][mode]
            need(
                expected["mean"] == fsum(v) / 256
                and expected["by_domain"]
                == {d: fsum(v[i * 64 : (i + 1) * 64]) / 64 for i, d in enumerate(DOMAINS)},
                "endpoint means changed",
            )
    need(discrepancy(rows, sources) == report["drift"], "development record changed")
    return tuple(
        dict(native=r["short"]["live"], pointer_off=r["short"]["live_no_pointer"]) for r in rows
    )


@dataclass(frozen=True, repr=False)
class Panel:
    header: dict
    docs: np.ndarray
    tags: tuple
    means: tuple
    shared_keys: tuple
    shifted: tuple
    controls: tuple

    def case(self, i):
        if i < 16:
            return self.controls[i]["key"], self.shifted[i]
        return self.tags[i - 16], self.docs[i - 16, -4096:].tolist()

    def check(self, i, frame, validate):
        validate(frame)
        if i < 16:
            need(
                fingerprint(frame) == fingerprint(self.controls[i]),
                "shared observer differs from archived token losses",
            )
        else:
            need(
                frame["key"] == self.tags[i - 16] and frame["means"] == self.means[i - 16],
                "ordinary label order or a native FP32 mean changed",
            )


def prepare(root, pilot, endpoint, shared, primary, base, arm, step, boundary):
    report, other = anchors(arm, step, boundary)
    snapshot = historical()
    from endpoint_correction import capture as correction
    from shared_stages import capture as stage
    from shared_text import restart, texts

    h, identity, raw, sources = correction.bind(root, pilot, arm, boundary)
    s = stage.config(arm, step, boundary)
    need(
        h == report["header"] and s == other["header"] and identity == s["identity"],
        "reader or implementation drift",
    )
    docs = _ordinary(raw, sources)
    del raw
    # No creation branch in the endpoint reader. The directory must already exist.
    frames, chain = correction.prefix(endpoint, h, report["receipt"], True)
    need(chain.hexdigest() == report["receipt"], "different endpoint witness")
    tags = tuple(fingerprint([h, source, i]) for i, source in enumerate(sources))
    rows = [
        correction.row_check(frame, tags[i], sources[i], i in AUDIT)
        for i, frame in enumerate(frames)
    ]
    means = _means(rows, sources, report)

    prior, chain = restart.read_prefix(shared, other["receipt"])
    need(
        chain.hexdigest() == other["receipt"] and len(prior) == 17 and prior[0] == s,
        "different shared witness",
    )
    sample = texts(pilot, primary, base)
    keys = _shifted(docs, sample)
    for i, ((meta, _), old) in enumerate(zip(sample, prior[1:], strict=True), 1):
        stage.validate(old)
        need(old["key"] == fingerprint([s, meta, i]), "shifted observer order")
    shifted = tuple(seq for _, seq in sample)
    del sample
    gc.collect()

    header = dict(
        version="ordinary-terms-v1",
        reader=identity,
        boundary=BOUNDARY,
        ordinary=ENDPOINT,
        endpoint_receipt=report["receipt"],
        shared=SHARED,
        shared_receipt=other["receipt"],
        historical=snapshot,
        implementation={
            p: sha256((HERE / p).read_bytes()).hexdigest()
            for p in ("__init__.py", "source.py", "archive.py", "capture.py")
        },
        precision=h["precision"],
        torch=h["torch"],
        split="development",
        shared_shift=256,
        observers=16,
        documents=256,
        span=16384,
        window=4096,
        targets=256,
    )
    return Panel(header, docs, tags, means, keys, shifted, tuple(prior[1:]))
