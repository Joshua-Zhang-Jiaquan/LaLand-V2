"""One opaque, all-or-nothing training-source check. No file or text query API."""

from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path
from stat import S_ISREG
import sys

from restart_audit import digest, file_hash
import tail_scope as scope

__all__ = ("verify",)
_ROOT = Path(__file__).resolve().parents[3]
_VERSION = "tail-filter-v1"
_AUDIT = "ecbaea931365fb58f4c94f8e1be064b041e6e39303048c4c1deacc90b69b8b19"
_SOURCE = "477faa9f3af5e1aae411ec361816391988675d10e7b2f305be01946329958a7b"
_BUILDER = "5c6e92f653f066e171d82a064f849928e2235f541d3763cf54d50a2ad036e3d3"
_CURATION = "e6589680186b363170caeb5f2215d98bc3d344c65603894ef02fe0edf3e54e43"
_SCOPE = "ee887ff96e4e8b8b829e8554e645558484dda8fc84fb18f7b5b995aeca66abf7"
_STORE = "c7581c8d9a0071b61ab8a918b779af919563b60b5a2b0ec8ff9923a58907083e"
_INPUT = "3856b6fc319ecb85977d38968061a0f136bff162f63865e9630b1b813849ca80"
_PROVENANCE = "5ccabaa6f8efa3f216b2c78db66f5e633677cebe13985f61ea915529aca96fc4"
_TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
_EXCLUSIONS = "5477e7997b3a5333cf5bea2a1beaeb19852e43e816b27d9a209b4df7a33582ad"
_TEXT = 248070


def _require(ok):
    if not ok:
        raise ValueError("training-source check failed")


def _sources():
    # Same overlay precedence as hl-nex-pilot/materialize.py. Never copy or import the trainer.
    source = _ROOT / "laland"
    overlay = _ROOT / "experiments/hl-nex-pilot/overlay/laland"
    hashes = {}
    for folder in (source, overlay):
        _require(folder.resolve(strict=True) == folder)
        for pattern in ("*.py", "*.json", "hl.sh"):
            for path in folder.glob(pattern):
                hashes[path.name] = file_hash(path)
    _require(
        digest(hashes) == _SOURCE and hashes["curation.py"] == _CURATION
        and file_hash(source / "curation.py") == _CURATION
        and file_hash(_ROOT / "experiments/hl-block200/build.py") == _BUILDER
        and Path(scope.__file__).resolve() == _ROOT / "experiments/icml2027/tail_scope/__init__.py"
        and file_hash(Path(scope.__file__)) == _SCOPE
    )


def _snapshot(path, pin):
    """Check the exact bytes consumed, including the file identity on both sides."""
    _require(path.is_absolute() and path.resolve(strict=True) == path)
    before = path.lstat()
    _require(S_ISREG(before.st_mode))
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        current = os.fstat(stream.fileno())
        _require(os.path.samestat(before, current) and S_ISREG(current.st_mode))
        # Bound scratch even if a stale input is much larger than the signed file.
        _require(file_digest(stream, "sha256").hexdigest() == pin)
        stream.seek(0)
        payload = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
    # Reading can advance atime. Compare only the object identity and change clocks.
    _require(path.resolve(strict=True) == path)
    for item in (current, after, path.lstat()):
        _require(os.path.samestat(before, item) and before.st_size == item.st_size
                 and before.st_mtime_ns == item.st_mtime_ns and before.st_ctime_ns == item.st_ctime_ns)
    _require(len(payload) == before.st_size and sha256(payload).hexdigest() == pin)
    return payload


def _metadata(pilot):
    raw = pilot.parent / "hl-pilot-fe920d6/raw"
    store = json.loads(_snapshot(pilot.parent / "hl-cache-fe920d6/store/manifest.json", _STORE))
    inputs = json.loads(_snapshot(raw / "input.json", _INPUT))
    _snapshot(raw / "provenance.json", _PROVENANCE)
    # The historical relative pointer predates the cache move. Never follow it.
    _require(
        store["complete"] is True and store["fixture"] is inputs["fixture"] is False
        and store["source"] == _SOURCE and store["manifest"] == _INPUT
        and store["raw"] == "../raw/input.json" and inputs["revision"].endswith(_PROVENANCE)
        and store["schema"] == inputs["schema"] == "hl_nex_u32_v1"
        and store["raw_tokens"] == inputs["raw_tokens"]
        and inputs["dtype"] == "<u4" and inputs["special_tokens"] == "as_stored"
        and inputs["vocab"] == store["vocab"] == 248320 and store["text_vocab"] == _TEXT
        and inputs["tokenizer"]["family"] == "qwen3.5"
        and inputs["tokenizer"]["path"] == "tokenizer.json"
        and inputs["tokenizer"]["sha256"] == _TOKENIZER
        and inputs["exclusions"]["path"] == "exclude.txt"
        and inputs["exclusions"]["sha256"] == _EXCLUSIONS
    )
    return raw


def _roster(pilot):
    report, pairs, entries = scope.audit(pilot)
    _require(
        digest(report) == _AUDIT and report["code"] == _SCOPE
        and report["members"] == digest([e.bind() for e in entries])
        and len(pairs) == 20 and len(entries) == 40
        and all(type(e) is scope.Entry for e in entries)
        and tuple(e.parent for e in entries) == tuple(t for p in pairs for t in (p.first, p.second))
        and Counter(p.first.domain for p in pairs) == {"math": 19, "zh": 1}
        and len({e.parent.identity for e in entries}) == len({e.content for e in entries}) == 40
        and len({e.prefix for e in entries}) == 40
        and report["distance"] == 266241 and report["targets"] == 40 * 256
        and report["training"] is False and report["token_files_read"] == report["model_calls"] == 0
    )
    return pairs, entries


def _check(pilot, audit_pin, load):
    _require(
        type(audit_pin) is str and audit_pin == _AUDIT and callable(load)
        and isinstance(pilot, Path) and pilot.resolve(strict=True) == pilot and pilot.is_dir()
        and sys.byteorder == "little" and memoryview(b"0000").cast("I").itemsize == 4
    )
    implementation = file_hash(Path(__file__))
    _sources()
    raw = _metadata(pilot)
    pairs, entries = _roster(pilot)
    pins = tuple(digest(e.bind()) for e in entries)
    from laland import curation
    from tokenizers import Tokenizer

    _require(Path(curation.__file__).resolve() == _ROOT / "laland/curation.py"
             and file_hash(Path(curation.__file__)) == _CURATION and curation.POLICY_VERSION == 2)
    tokenizer = Tokenizer.from_buffer(_snapshot(raw / "tokenizer.json", _TOKENIZER))
    _require(tokenizer.get_vocab_size(with_added_tokens=True) == _TEXT)

    class TrainingList:
        # Retain the original load_exclusions UTF-8-SIG and newline handling without reopening.
        suffix = ".txt"

        @staticmethod
        def open(*, encoding):
            _require(encoding == "utf-8-sig")
            data = _snapshot(raw / "exclude.txt", _EXCLUSIONS)
            return TextIOWrapper(BytesIO(data), encoding=encoding)

    reject = curation.Exclusions(curation.load_exclusions(TrainingList()))
    inventory = sha256()
    passed = True

    def inspect(blob, entry=None):
        nonlocal passed
        identity = sha256(blob).digest()
        if entry is not None:
            _require(entry.content == identity.hex() and int(entry.content[:8], 16) % 1000 >= 15)
        values = memoryview(blob).cast("I")
        _require(0 < len(values) <= 1048576 and max(values) < _TEXT)
        text = tokenizer.decode(values.tolist(), skip_special_tokens=False)
        if entry is not None:
            prefix = curation.normalized(text[:2048]).encode("utf-8")
            _require(sha256(prefix).hexdigest() == entry.prefix)
        clean = curation.normalized(text)
        if reject.matches(clean, [clean, curation.problem_stem(text)]):
            passed = False
        inventory.update(identity)

    for i, pair in enumerate(pairs):
        halves = []
        for j in (2 * i, 2 * i + 1):
            member = entries[j]
            _require(digest(member.bind()) == pins[j])
            start, split, target, end = scope.geometry(member.parent, pair)
            _require(target - split == 266240 and end - target == 256)
            data = load(member)
            _require(digest(member.bind()) == pins[j])
            _require(type(data) is bytes and len(data) == 4 * member.parent.length)
            inspect(data, member)
            inspect(data[4 * start:4 * end])
            inspect(data[4 * split:4 * end])
            inspect(data[4 * (target - 3840):4 * end])
            halves.append((data[4 * start:4 * split], data[4 * split:4 * end]))
            del data
        for own, donor in ((0, 1), (1, 0)):
            inspect(halves[donor][0] + halves[own][1])
    _require(tuple(digest(e.bind()) for e in entries) == pins
             and file_hash(Path(__file__)) == implementation)
    commitment = digest(dict(version=_VERSION, audit=_AUDIT, source=_SOURCE,
                             implementation=implementation, store=_STORE,
                             views=inventory.hexdigest(), passed=passed))
    return dict(version=_VERSION, passed=passed, commitment=commitment)


def verify(pilot, audit_pin, load):
    """Require the authenticated 40-member audit and a trusted load(entry) returning bytes."""
    try:
        return _check(pilot, audit_pin, load)
    except Exception:
        # No content, source paths, callback errors or individual filter results leave the API.
        return dict(version=_VERSION, passed=False, commitment=None)
