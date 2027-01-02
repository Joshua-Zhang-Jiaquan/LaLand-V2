"""Ordinary F2 development scores with fixed 4K neural history."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PROTOCOL = "7855295a77bb55d2a7272e62ed84b82681c67eb735f5e066ae1915c4dd1eabce"
ANCHOR = "a36c4b258ffcc1525bf0d637df8d8bd399e7795835b9610798f4ccbae0fd4e38"
SHARED = "9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3"
SOURCES = ("english", "chinese", "math", "qa")
LEVELS = ("native4", "online4", "keyed4", "fixed4", "adaptive4", "intact", "exchange")
CONTRASTS = {
    "short_keys": ("keyed4", "adaptive4"),
    "more_history": ("adaptive4", "intact"),
    "opening": ("exchange", "intact"),
    "neural": ("native16", "intact"),
}
SLICE = dict(all=slice(None), first=slice(0,None,32), other=tuple(i for i in range(256) if i%32))
VERSION = "f2-ordinary-backoff-v1"
TOL = 2e-10


def check(test, text):
    if not test:
        raise ValueError(text)


def pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def wire(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read(path, digest):
    check(pin(digest) and path.is_file() and not path.is_symlink(), "bad input or digest")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, "unexpected input bytes")
    return json.loads(raw)


def frozen():
    check(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == PROTOCOL, "changed design")
    h = read(HERE.parent / "endpoint_correction/evidence/F2.json", ANCHOR)
    other = read(HERE.parent / "backoff_shared/result.json", SHARED)
    check(h["header"]["arm"] == "F2" and other["documents"] == 16
          and other["split"] == "development" and other["step"] == 11778, "mismatched prior")
    return h


def decisions(effects):
    yes = {key: effects[key]["band95"][0] > 0 for key in CONTRASTS}
    return dict(short_keys=yes["short_keys"], extra_history=yes["more_history"] and yes["opening"],
                below_native16=yes["neural"], all_pass=all(yes.values()))
