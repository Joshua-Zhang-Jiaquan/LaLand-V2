"""Independent two-owner family, deterministic identities and token accounting."""

import hashlib
import json
from pathlib import Path

from .data import checksum

ROOT = Path(__file__).parent
SIZES = ("tiny", "pilot", "full")
VARIANTS = ("low", "slow", "iterative", "diffusion")
LIMIT = 4_000_000_000
EXPECTED = {"pilot": (297911232, 244742217), "full": (2019822080, 3478344825)}
SEGMENT = 4096
REPLAY_GROUP = 16
PROBE_STEPS = 2
PROFILE_WARMUP = 20
PROFILE_STEPS = PROFILE_WARMUP + 100


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def identity():
    files = sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("*.json")) + [ROOT / "hl.sh"]
    return digest({p.name: checksum(p) for p in files})


def seed(*keys):
    return int(digest(keys)[:15], 16)


def batch_windows(context):
    """Global windows per update, independent of microbatching or rank count."""
    return 2 if context < 4096 else max(16, 524288 // context)


def recipe(size="full", **changes):
    doc = json.loads((ROOT / "hl_recipe.json").read_text())
    if size not in SIZES:
        raise ValueError("Unknown H/L size")
    config = {k: v for k, v in doc.items() if k not in SIZES}
    config.update(doc[size], size=size)
    if set(changes) - config.keys():
        raise ValueError("Unknown override")
    config.update(changes)
    validate(config)
    return config


def validate(c):
    if c["family"] != "hl_v1" or c["size"] not in SIZES or c["version"] != 1:
        raise ValueError("Wrong model family or size")
    for name, n in (("low", 3), ("high", 3), ("ref", 2), ("ranks", 4), ("ref_ranks", 4)):
        if len(c[name]) != n or any(type(i) is not int or i <= 0 for i in c[name]):
            raise ValueError("Invalid dimensions " + name)
    for k in (
        "vocab",
        "stride",
        "rounds",
        "head",
        "memory",
        "plan",
        "topk",
        "capacity",
        "page",
        "context",
        "windows",
        "split",
    ):
        if type(c[k]) is not int or c[k] <= 0:
            raise ValueError("Invalid " + k)
    if any(c[k][0] % c["head"] for k in ("low", "high", "ref")):
        raise ValueError("Nonintegral head count")
    if c["split"] >= c["low"][1] or c["topk"] > c["capacity"] or c["plan"] > c["low"][0]:
        raise ValueError("Invalid split, archive or plan dimensions")
    if c["size"] != "tiny" and (c["vocab"] != 248320 or c["plan"] != 128):
        raise ValueError("Invalid text vocabulary or latent shape")
    text_vocab = c.get("text_vocab", c["vocab"])
    if type(text_vocab) is not int or not 0 < text_vocab <= c["vocab"]:
        raise ValueError("Invalid tokenizer ID range")


def spec(c, name):
    d, *_, ff = c[name]
    heads = d // c["head"]
    ranks = c["ref_ranks" if name == "ref" else "ranks"]
    return dict(
        width=d,
        ffn_width=ff,
        conv_kernel=4,
        heads=heads,
        head_dim=c["head"],
        decay_band_head_counts=[heads // 4 + int(i < heads % 4) for i in range(4)],
        gate_ranks=dict(zip("fbgw", ranks)),
    )


def check_counts(counts):
    if set(counts) != {"L", "H"} or any(not 0 < n < LIMIT for n in counts.values()):
        raise ValueError("Require exactly two owners, each strictly below 4B")
    return counts


def ownership(pair):
    owners = [{id(p): p.numel() for p in module.parameters()} for module in (pair.low, pair.high)]
    if (
        owners[0].keys() & owners[1].keys()
        or set(map(id, pair.parameters())) != owners[0].keys() | owners[1].keys()
    ):
        raise ValueError("Overlapping or unowned parameters")
    return check_counts({k: sum(ps.values()) for k, ps in zip(("L", "H"), owners)})


def schedule(c):
    batch = c["windows"] * c["context"]
    return [
        (n, (n + batch // 2) // batch, ((n + batch // 2) // batch) * batch) for n in c["targets"]
    ]
