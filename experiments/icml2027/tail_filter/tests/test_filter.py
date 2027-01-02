"""Synthetic stand-ins for the training inputs, matcher dependency and tokenizer."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from paired_tails import Host, Pair, Tail
from restart_audit import digest
import tail_filter as f
from tail_scope import Entry

TAKE = 4096
LENGTH = 274432
SPLIT = TAKE + 4096
TARGET = SPLIT + 266240


class Index(dict):
    def add_word(self, word, payload):
        self[word] = payload

    def make_automaton(self):
        pass

    def iter(self, text):
        return (x for x in self if x in text)


class Tokenizer:
    def __init__(self):
        self.sizes = []

    def from_buffer(self, data):
        if data != b"generated":
            raise ValueError
        return self

    def get_vocab_size(self, *, with_added_tokens):
        return 248070 if with_added_tokens else 0

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise ValueError
        self.sizes.append(len(ids))
        return bytes(ids).translate(None, b"\0").decode("ascii")


def put(path, data):
    if type(data) is dict:
        data = json.dumps(data).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def body(i):
    payload = bytearray(4 * (TAKE + LENGTH))

    def write(where, text):
        payload[where * 4:(where + len(text)) * 4:4] = text.encode()

    write(0, f"Doc {i:02}   " + "X" * 2050)
    write(SPLIT - 6, f"left{i:02}right{i:02}")
    write(TARGET, f"answer{i:02}")
    for j in range(100):
        write(TARGET + 300, f"z{j:02}")
        if int(sha256(payload).hexdigest()[:8], 16) % 1000 >= 15:
            return bytes(payload)
    raise AssertionError


def panel(root):
    entries, pairs = [], []
    for i in range(40):
        d = "math" if i >= 2 else "zh"
        t = Tail(d + "_generated", i, 0, TAKE, TAKE + LENGTH)
        prefix = sha256((f"doc {i:02} " + "x" * (2048 - 9)).encode()).hexdigest()
        entries.append(Entry(t, root / str(i), sha256(body(i)).hexdigest(), prefix,
                             digest(i), digest([i]), i, 0))
        if i % 2:
            step = 11651 + i // 2
            pairs.append(Pair(entries[-2].parent, t, Host(step, 0, d), Host(step, 1, d)))
    return tuple(pairs), tuple(entries)


class Check(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent))
        home = Path(tmp)
        self.pilot = home / "pilot"
        self.pilot.mkdir()
        self.raw = home / "hl-pilot-fe920d6/raw"
        self.raw.mkdir(parents=True)
        self.store = home / "hl-cache-fe920d6/store"
        self.store.mkdir(parents=True)
        self.pairs, self.entries = panel(home)
        self.report = dict(code=f._SCOPE, training=False, distance=266241,
                           targets=10240, token_files_read=0, model_calls=0)
        self.audit = self.enterContext(patch.object(f.scope, "audit"))
        self.tokenizer = Tokenizer()
        # Only laland.curation implements the normalization, short-key and matching policy.
        self.enterContext(patch.object(sys, "path", [str(f._ROOT), *sys.path]))
        self.enterContext(patch.dict(sys.modules, {
            "tokenizers": SimpleNamespace(Tokenizer=self.tokenizer),
            "ahocorasick": SimpleNamespace(Automaton=Index),
        }))
        self.calls = []

    def fixture(self, exclusion=b"unknown material", edit=None):
        raw = self.raw
        provenance = put(raw / "provenance.json", {})
        tokenizer = put(raw / "tokenizer.json", b"generated")
        exclusions = put(raw / "exclude.txt", exclusion)
        base = dict(schema="hl_nex_u32_v1", fixture=False, vocab=248320, raw_tokens=5)
        meta = dict(base, dtype="<u4", revision="training-" + provenance, special_tokens="as_stored",
                    tokenizer=dict(family="qwen3.5", path="tokenizer.json", sha256=tokenizer),
                    exclusions=dict(path="exclude.txt", sha256=exclusions))
        if edit:
            edit(meta)
        source = put(raw / "input.json", meta)
        manifest = put(self.store / "manifest.json",
                       dict(base, complete=True, source=f._SOURCE, manifest=source,
                            raw="../raw/input.json", text_vocab=248070))
        self.report["members"] = digest([e.bind() for e in self.entries])
        self.audit.return_value = self.report, self.pairs, self.entries
        return patch.multiple(f, _TOKENIZER=tokenizer, _EXCLUSIONS=exclusions, _STORE=manifest,
                              _PROVENANCE=provenance, _INPUT=source, _AUDIT=digest(self.report))

    def load(self, entry):
        self.calls.append(entry)
        return body(entry.parent.group)

    def invalid(self, **overrides):
        out = f.verify(self.pilot, overrides.get("pin", f._AUDIT),
                       overrides.get("load", self.load))
        self.assertEqual(out, dict(version="tail-filter-v1", passed=False, commitment=None))

    def test_complete(self):
        with self.fixture():
            out = f.verify(self.pilot, f._AUDIT, self.load)
        self.assertEqual(set(out), {"passed", "commitment", "version"})
        self.assertIs(out["passed"], True)
        self.assertRegex(out["commitment"], "^[0-9a-f]{64}$")
        self.assertEqual(self.calls, list(self.entries))
        views = [278528, 270592, 266496, 4096]
        self.assertEqual(self.tokenizer.sizes, (views * 2 + [270592] * 2) * 20)

    def test_both_directions_and_late_full_record(self):
        for needle in (b"\xef\xbb\xbfLEFT00right01", b"left01RIGHT00",
                       b"answer39" + body(39)[4 * (TARGET + 300):4 * (TARGET + 303):4]):
            with self.subTest(needle=needle), self.fixture(needle):
                self.calls.clear()
                result = f.verify(self.pilot, f._AUDIT, self.load)
                self.assertIs(result["passed"], False)
                self.assertRegex(result["commitment"], "^[0-9a-f]{64}$")
                self.assertEqual(self.calls, list(self.entries))

    def test_audit_precedes_load(self):
        with self.fixture():
            self.invalid(pin=digest(1))
            self.audit.assert_not_called()
            self.audit.return_value = self.report, self.pairs, self.entries[::-1]
            self.invalid()
            self.audit.return_value = dict(self.report, training=True), self.pairs, self.entries
            self.invalid()
        self.assertEqual(self.calls, [])

    def test_metadata_filter_and_policy(self):
        with self.fixture():
            put(self.raw / "exclude.txt", b"altered")
            self.invalid()
        with self.fixture(edit=lambda m: m["exclusions"].update(path="unknown")):
            self.invalid()
        with self.fixture(), patch.object(f, "_CURATION", "0" * 64):
            self.invalid()
        with self.fixture():
            asset = self.raw / "exclude.txt"
            alt = self.raw / "elsewhere"
            asset.rename(alt)
            asset.symlink_to(alt)
            self.invalid()
        self.assertEqual(self.calls, [])

    def test_source_error_is_opaque(self):
        def broken(e):
            raise OSError("unexpected private input")

        with self.fixture():
            for loader in (broken, lambda _: body(0)[:-1], lambda _: body(1),
                           lambda _: bytearray(body(0))):
                self.invalid(load=loader)
        self.assertEqual(self.tokenizer.sizes, [])

    def test_changed_entry(self):
        def switched(e):
            object.__setattr__(e, "content", self.entries[1].content)
            object.__setattr__(e, "prefix", self.entries[1].prefix)
            return body(1)

        with self.fixture():
            self.invalid(load=switched)
        self.assertEqual(self.tokenizer.sizes, [])

    def test_wrong_signed_manifest(self):
        for key, bad in (("source", digest("other")), ("raw", "../unexpected/input.json"),
                         ("fixture", True), ("text_vocab", 248320)):
            with self.subTest(field=key), self.fixture():
                path = self.store / "manifest.json"
                record = json.loads(path.read_bytes())
                record[key] = bad
                with patch.object(f, "_STORE", put(path, record)):
                    self.invalid()
        self.assertEqual(self.calls, [])

    def test_changed_prefix(self):
        self.entries = (replace(self.entries[0], prefix=digest("wrong")), *self.entries[1:])
        with self.fixture():
            self.invalid()
        self.assertEqual(self.tokenizer.sizes, [278528])

    def test_bad_id_precedes_decode(self):
        data = (248070).to_bytes(4, "little") + body(0)[4:]
        self.entries = (replace(self.entries[0], content=sha256(data).hexdigest()), *self.entries[1:])
        with self.fixture():
            self.invalid(load=lambda _: data)
        self.assertEqual(self.tokenizer.sizes, [])
