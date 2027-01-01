"""Use independently replayed F2 development scores. No model dependency."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import data
import dual_history
from donor_65 import members
from restart_audit import digest
from short_reader_262 import index as prior
from short_report_262 import evidence
from suffix_cache import index, engine, oracle
import window_gain

from . import require, analysis, reference

HERE = Path(__file__).resolve().parent
DESIGN = "5eb34cc168bdaad653d91fa70e2f92d4447c8213e517072061bdc86a5d10fde9"
STEPS = (11650, 11778)


def code():
    files = [
        HERE / "__init__.py",
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                analysis,
                reference,
                prior,
                data,
                members,
                index,
                engine,
                oracle,
                dual_history,
                window_gain,
                evidence,
            )
        ],
    ]
    return digest([members.sha(p) for p in files])


def checked(stage, first, second, expected, receipt, source):
    require(
        type(stage) is int
        and stage in STEPS
        and all(evidence.pin(h) for h in (expected, receipt))
        and first.resolve(strict=True) == first
        and second.resolve(strict=True) == second
        and not first.samefile(second)
        and members.sha(second) == expected == members.sha(first),
        "require separate, byte-identical parent captures and pins",
    )
    if stage == 11650:
        require(source is None, "earlier stage has no remote endpoint")
        parent, _ = evidence.verify(first, expected)
    else:
        from short_endpoint.table import verify

        require(evidence.pin(source), "matched endpoint digest required")
        parent = verify(first, expected, source)
    require(
        parent["arm"] == "F2"
        and parent["step"] == stage
        and parent["archive"] == receipt
        and parent["pairs"] == 20
        and parent["seed"] == 42
        and parent["split"] == "development"
        and parent["population"] == "constructed"
        and parent["select"] is False
        and parent["targets"] == 10240
        and parent["numpy"] == np.__version__,
        "different source or environment",
    )
    return parent


def _local(row, i, stage):
    """One score per target. At 11,650 each archive also included the long path."""
    older = stage == 11650
    name, flag, count = ("loss", "mutations", 4) if older else ("local", "audits", 2)
    require(
        set(row) == {"pair", flag, name}
        and type(row["pair"]) is int
        and row["pair"] == i
        and type(row[flag]) is int
        and row[flag] == (count if i in (0, 10) else 0)
        and type(row[name]) is str,
        "wrong archive pair",
    )
    raw = b64decode(row[name], validate=True)
    require(len(raw) == (4096 if older else 2048), "truncated scores")
    values = np.frombuffer(raw, dtype="<f4").reshape(2, -1, 256)
    require(np.isfinite(values).all() and values.min() >= 0, "bad loss")
    return values[:, 0].astype(np.float64)


def archive(folder, meta):
    stage = meta["step"]
    names = ["bind.json"] + [f"pair-{i:02d}.json" for i in range(20)]
    require(
        folder.resolve(strict=True) == folder
        and not (folder.stat().st_mode & 0o077)
        and not folder.is_relative_to(HERE.parents[2])
        and sorted(p.name for p in folder.glob("*.json")) == names,
        "separate private archive required",
    )
    h = sha256()
    scores = []
    for i, name in enumerate(names):
        path = folder / name
        require(path.is_file() and not path.is_symlink(), "bad record")
        raw = path.read_bytes()
        h.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())
        row = json.loads(raw)
        if i == 0:
            omitted = {
                "archive",
                "pairs",
                "targets",
                "results",
                "mutations" if stage == 11650 else "local_mutations",
            }
            require(
                digest(row)
                == digest({k: v for k, v in meta.items() if k not in omitted}),
                "wrong source binding",
            )
        else:
            scores.append(_local(row, i - 1, stage))
    require(h.hexdigest() == meta["archive"], "wrong private receipt")
    return np.concatenate(scores)


def panel(pilot, meta):
    """Only the verified constructed development inventory, in prior receipt order."""
    folder = pilot / "long-dev"
    require(
        folder.resolve(strict=True) == folder
        and not (folder / "tokens.u32").is_symlink(),
        "redirected development bundle",
    )
    release, rows, groups, _ = members.inventory(pilot)
    packet = data.Bundle(folder)
    require(
        packet.info == release
        and packet.rows == rows
        and packet.x.shape == (40, 524288)
        and packet.x.dtype == np.dtype("<u4"),
        "changed development data",
    )
    span = analysis.SCOPE[meta["step"]][0]
    docs = []
    h = sha256()
    for i in groups[0] + groups[1]:
        raw = packet.x[i, -span:].tobytes()
        h.update(raw)
        docs.append(np.frombuffer(raw, dtype="<u4"))
    require(h.hexdigest() == meta["docs"], "different documents or crop order")
    return docs


def run(stage, pilot, private, first, second, expected, receipt, source=None):
    require(members.sha(HERE / "DESIGN.md") == DESIGN, "changed registration")
    parent = checked(stage, first, second, expected, receipt, source)
    native = archive(private, parent)
    docs = panel(pilot, parent)
    items = []
    for i, recipient in enumerate(docs):
        items.append(analysis.score(recipient, docs[i ^ 1], native[i], stage))
        if (i + 1) % 10 == 0:
            print((i + 1) // 2, "pairs checked", file=sys.stderr, flush=True)
    return dict(
        version="copy-path-v1",
        design=DESIGN,
        implementation=code(),
        step=stage,
        arm="F2",
        seed=42,
        split="development",
        population="constructed",
        select=False,
        width=analysis.SCOPE[stage][0],
        pairs=20,
        targets=10240,
        numpy=str(np.__version__),
        parent=expected,
        archive=receipt,
        source=source,
        **analysis.aggregate(items, parent),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--stage", choices=STEPS, type=int, required=True)
    for name in ("pilot", "private", "first", "second"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("expected", "receipt", "source"):
        parser.add_argument("--" + name, required=name != "source")
    print(
        json.dumps(
            run(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
