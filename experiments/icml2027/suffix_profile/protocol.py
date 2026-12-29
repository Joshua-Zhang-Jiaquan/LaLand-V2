"""One frozen four-screen development panel, fixed batch identities and timing design."""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import architecture
import data
import evaluate
import packed_suffix
from packed_suffix import scorer
from training import config
from context_dev import archive, score
from data import check, sha
from evaluation import development as native, score_checkpoint as frozen
from evaluation.long_context import digest, is_hash


VERSION = "suffix-profile-development-v1"
LABELS = ("17-lexical", "21-local", "27-flat", "28-flat-loop")
ARMS = tuple("s" + x + "-s42" for x in LABELS)
PARAMETERS = (199690785, 200198305, 199690785, 200198305)
TRAINER = "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284"
RELEASE = "06ca946929110acb26b94843ac9e5b1354330afc3a11aab657c4ac9ad7559256"
PANEL = "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
NATIVE = "75329c2ecbbb9f46e889e628ebd5e279ff7d73fec1600b713b86d0b5e3d1f955"
PACKED = "71d355e854ecaa4bdfb65e6adeb7406b8535fc583598800257199af6f78693a5"
LOADER = "72c1e50d31563ba765cad9c3c9259cd74110eef5908de6c918de10c3fb63e96c"
WORLD = 8
SEED = 42
SUFFIX = 256
LENGTHS = (4096, 16384)
METHODS = ("native", 4, 8, 16, 31)
DOMAINS = evaluate.DOMAINS
BATCH = 2
WARMUPS = 2
REPEATS = 10
CAP = 70 * 2**30
STEP = 512
POSITIONS = 268435456
FIELDS = ("nll", "first", "accuracy", "first_accuracy", "masked", "background")
STRIPES = 4
BATCHES = 16


def source_id():
    check(
        config.identity("research") == TRAINER
        and frozen.source_id() == LOADER
        and sha(Path(native.__file__)) == NATIVE
        and sha(Path(scorer.__file__)) == PACKED
        and PANEL == data.PANEL == evaluate.PANEL == score.PANEL_PIN
        and TOKENIZER == data.TOKENIZER == score.TOKENIZER_PIN
        and native.SUFFIX == SUFFIX
        and tuple(DOMAINS) == ("english", "chinese", "math", "qa"),
        "unrecognized development scorer release",
    )
    files = {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}
    for module in (packed_suffix, archive, score):
        files[module.__name__] = sha(Path(module.__file__))
    return digest(
        dict(
            files=files,
            protocol=VERSION,
            trainer=TRAINER,
            loader=LOADER,
            native=NATIVE,
            packed=PACKED,
        )
    )


@lru_cache(maxsize=4)
def expected(i):
    # The four registered screen recipes share the same lexical anchor and optimizer.
    options = dict(
        size="200m",
        memory="additive",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        adjusted=True,
        correction="surviving",
        decoder="diffusion",
        hierarchy=i < 2,
    )
    if i % 2:
        options.update(refinement="deterministic", rounds=2)
    recipe = config.Recipe(
        id=ARMS[i],
        steps=STEP,
        seed=SEED,
        model="research",
        architecture=options,
        answer_weight=0.05,
        router_weight=0.0,
        state_weight=0.0,
        policy=[12, 1024, 65],
        pin_steps=[128, 512],
        pin_hours=[1.0],
    )
    return recipe.fixed(), asdict(architecture.preset(**options))


def validate(meta, i, pin):
    recipe, cfg = expected(i)
    check(
        is_hash(pin)
        and meta["sha256"] == pin
        and meta.get("split", "development") == "development"
        and meta["source"] == TRAINER
        and meta["release_sha256"] == RELEASE
        and digest(meta["recipe"]) == digest(recipe)
        and digest(meta["config"]) == digest(cfg)
        and meta["seed"] == SEED
        and meta["step"] == STEP
        and meta["tokens"] == POSITIONS
        and meta["world"] == WORLD
        and meta["inventory"] == frozen.INVENTORY
        and meta["screen"] == frozen.diagnose.SCREEN
        and meta["long_dev"] == config.LONG_DEV
        and meta["annotations"] is None,
        "incorrect screen, split or frozen release",
    )


def pins(values):
    check(
        len(values) == len(ARMS) == len(set(values)) and all(is_hash(x) for x in values),
        "supply four distinct independently verified checkpoint digests",
    )


def _side(path):
    def unique(items):
        check(len(dict(items)) == len(items), "duplicate sidecar field")
        return dict(items)

    side = json.loads(path.with_suffix(".json").read_bytes(), object_pairs_hook=unique)
    digest(side)
    return side


def inputs(paths, hashes):
    pins(hashes)
    check(
        len(paths) == len(ARMS) and all(p.name == "step-000512.pt" and p.is_file() for p in paths),
        "four step-512 checkpoints required in S17 S21 S27 S28 order",
    )
    records = []
    for i, (path, pin) in enumerate(zip(paths, hashes, strict=True)):
        side = _side(path)
        validate(side, i, pin)
        records.append(side)
    return records


def identity(i, pin):
    recipe, cfg = expected(i)
    return dict(
        arm=ARMS[i],
        model="research",
        positions=POSITIONS,
        step=STEP,
        seed=SEED,
        parameters=PARAMETERS[i],
        copy_dim=64,
        source=TRAINER,
        sha256=pin,
        evaluator=LOADER,
        config=digest(cfg),
        recipe=digest(recipe),
        release=RELEASE,
    )


def load(path, root, device, rank, side, i):
    model, ident = frozen.load(path, root, device, rank)
    record = archive.receipt(side, ident)
    check(
        record == dict(identity(i, side["sha256"]), sidecar=digest(side))
        and digest(_side(path)) == digest(side)
        and digest(asdict(model.cfg)) == record["config"]
        and model.bos.device == device
        and not any(m.training for m in model.modules()),
        "frozen loader changed identity",
    )
    return model


def documents(root):
    panel = evaluate.panel(root)
    check(
        panel.shape == (4, 64, 16896)
        and panel.dtype == np.dtype("<u4")
        and hashlib.sha256(panel).hexdigest() == PANEL,
        "invalid development panel",
    )
    # No byte metrics are measured. Bind the tokenizer without loading another corpus.
    check(sha(root.parent / "hl-next16/raw/tokenizer.json") == TOKENIZER, "unrecognized tokenizer")
    return panel


def starts(rank):
    check(type(rank) is int and 0 <= rank < WORLD, "invalid worker")
    return [(d, BATCH * (rank + WORLD * j)) for d in range(len(DOMAINS)) for j in range(STRIPES)]


def samples(panel, rank):
    return [panel[d, s : s + BATCH, : LENGTHS[-1]] for d, s in starts(rank)]


def slots(rank):
    return [64 * d + s + j for d, s in starts(rank) for j in range(BATCH)]


def commitments(rows, rank):
    return [
        dict(
            slot=slot,
            source=native._digest(doc),
            short=native._digest(doc[-LENGTHS[0] :]),
            suffix=native._digest(doc[-SUFFIX:]),
        )
        for slot, doc in zip(slots(rank), (doc for docs in rows for doc in docs), strict=True)
    ]


def order(index):
    """Ten Williams rows. Every ordered adjacent pair appears twice."""
    first = [0, 1, 4, 2, 3]
    return tuple((j + index) % 5 for j in (first if index % 10 < 5 else reversed(first)))


def trials(i, length, rank):
    """Yield (repeat, batch, method index). Timed calls cover one rank batch per domain."""
    for repeat in range(-WARMUPS, REPEATS):
        for d in range(4) if repeat >= 0 else ((repeat + i + length) % 4,):
            batch = d * STRIPES + (d + rank) % STRIPES
            for method in order(repeat + d + i + length):
                yield repeat, batch, method
