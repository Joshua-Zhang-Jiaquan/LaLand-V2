"""Offline verification of the original Qwen base reference, without any prompt data."""

from hashlib import sha256
import json
from pathlib import Path

MODEL = "Qwen/Qwen3.5-35B-A3B-Base"
REVISION = "0f0813072d2358973511097385626f21fcb6d422"
BASE = "fdf337a8e4032518f517cf21abd59dc896032819157c2315201cfbe12028d0da"
NEX = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
REFERENCE = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
INDEX = "model.safetensors.index.json"
METADATA = ("config.json", "tokenizer.json", "tokenizer_config.json", INDEX)
NATIVE = 262144
ASSIGNED = 248066
CANDIDATE = 248070


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compact(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def load():
    b = Path(__file__).with_name("base.json").read_bytes()
    check(sha256(b).hexdigest() == BASE, "reference metadata changed")
    return validate(json.loads(b))


def projected(files):
    # Use exactly the legacy local snapshot digest's file set at this revision.
    # tokenizer_config.json has a separate pin but isn't in that digest.
    return sha256(
        compact({k: v["sha256"] for k, v in files.items() if k != "tokenizer_config.json"})
    ).hexdigest()


def validate(row):
    check(
        row["model"] == MODEL and row["revision"] == REVISION and row["state"] == "metadata-only",
        "unregistered comparison",
    )
    shards = row["shards"]
    check(
        set(shards) == {f"model.safetensors-{i:05d}-of-00014.safetensors" for i in range(1, 15)},
        "incomplete shard identity",
    )
    meta = row["metadata"]
    check(
        set(meta) == set(METADATA) and meta["tokenizer.json"]["sha256"] == REFERENCE,
        "missing metadata",
    )
    files = {**shards, **meta}
    for value in files.values():
        h = value["sha256"]
        check(
            type(value["size"]) is int
            and value["size"] > 0
            and type(h) is str
            and len(h) == 64
            and set(h) <= set("0123456789abcdef"),
            "bad file commitment",
        )
    check(
        len({v["sha256"] for v in files.values()}) == len(files)
        and sum(v["size"] for v in shards.values()) == row["shard_bytes"] == 71903877960
        and row["tensor_bytes"] == 71903655008
        and row["tensors"] == 1811
        and projected(files) == row["projected_snapshot_sha256"],
        "inconsistent reference totals",
    )
    return row


def checksum(path):
    h = sha256()
    with path.open("rb") as reader:
        for piece in iter(lambda: reader.read(1048576), b""):
            h.update(piece)
    return h.hexdigest()


def verify_file(path, info):
    check(
        path.is_file() and path.stat().st_size == info["size"] and checksum(path) == info["sha256"],
        "local file differs from declared revision",
    )


def index_check(data, row):
    names = list(data["weight_map"].values())
    check(
        len(names) == row["tensors"]
        and set(names) == set(row["shards"])
        and data["metadata"]["total_size"] == row["tensor_bytes"],
        "wrong shard coverage",
    )


def verify_metadata(folder):
    row = load()
    for name, record in row["metadata"].items():
        verify_file(folder / name, record)
    index_check(json.loads((folder / INDEX).read_bytes()), row)
    config = json.loads((folder / "config.json").read_bytes())
    cfg = config["text_config"]
    check(
        config["model_type"] == "qwen3_5_moe"
        and cfg["max_position_embeddings"] == NATIVE
        and cfg["rope_parameters"]["rope_type"] == "default"
        and cfg["eos_token_id"] == 248044
        and cfg["vocab_size"] == 248320,
        "wrong base text head",
    )
    return row


def verify_shards(folder, row):
    # Fail on extra weight/index files or a generation_config that would change
    # the file set used by laland.hl_reference.snapshot_digest.
    names = {
        f.name
        for pattern in ("*.safetensors", "*.safetensors.index.json", "generation_config.json")
        for f in folder.glob(pattern)
    }
    check(names == set(row["shards"]) | {INDEX}, "missing or extra snapshot files")
    for name, record in row["shards"].items():
        verify_file(folder / name, record)


def verified_base(folder):
    """Require the full local payload. Never turn remote metadata alone into a local receipt."""
    meta = verify_metadata(folder)
    verify_shards(folder, meta)
    return dict(model=MODEL, revision=REVISION, checkpoint=meta["projected_snapshot_sha256"])


def verify_hub(path, folder):
    """Optional cross-check against a saved public Hub revision response with blobs."""
    from hashlib import sha1

    data = verify_metadata(folder)
    info = json.loads(path.read_bytes())
    check(info["sha"] == REVISION and info["id"] == MODEL, "wrong Hub revision")
    rows = {item["rfilename"]: item for item in info["siblings"]}
    check(
        len(rows) == len(info["siblings"])
        and "generation_config.json" not in rows
        and {k for k in rows if k.endswith(".safetensors")} == set(data["shards"])
        and {k for k in rows if k.endswith(".safetensors.index.json")} == {INDEX},
        "Hub file inventory",
    )
    for name, entry in {**data["metadata"], **data["shards"]}.items():
        item = rows[name]
        check(item["size"] == entry["size"], "Hub file size")
        if name in data["metadata"]:
            check(entry["git_blob"] == item["blobId"], "Hub metadata blob")
        if "lfs" in item:
            check(
                item["lfs"]["size"] == entry["size"] and item["lfs"]["sha256"] == entry["sha256"],
                "Hub LFS file",
            )
        else:
            check(name in data["metadata"], "missing shard hash")
            blob = (folder / name).read_bytes()
            header = b"blob " + str(len(blob)).encode() + b"\x00"
            check(
                sha1(header + blob, usedforsecurity=False).hexdigest() == item["blobId"],
                "Git blob mismatch",
            )
