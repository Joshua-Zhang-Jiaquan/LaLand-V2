"""Generated CPU inputs only. No training code or readers are imported."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from ordinary_terms import BOUNDARY, anchors, archive
from ordinary_terms import capture as recording
from ordinary_terms.source import KEYS, Panel, _ordinary, _shifted, _means, DOMAINS, SCORES


def frame(i):
    return {
        "key": f"generated-{i}",
        "native": [float(i + 1)] * 256,
        "pointer_off": [float(i + 2)] * 256,
        "means": dict(native=float(i + 1), pointer_off=float(i + 2)),
    }


def check(r):
    for k in ("native", "pointer_off"):
        if len(r[k]) != 256 or r["means"][k] != sum(r[k]) / 256:
            raise ValueError("different generated mean")


def emit(path, obj):
    with path.open("x") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")


class Sources(unittest.TestCase):
    def test_public_pins_and_assignment(self):
        a, b = anchors("F2", 11778, BOUNDARY)
        self.assertEqual(a["header"]["checkpoint"], b["header"]["identity"]["checkpoint"])
        self.assertTrue(a["receipt"].startswith("0cfaad9e0a1cb74605"))
        for args in (("F1", 11778, BOUNDARY), ("F2", 11778.0, BOUNDARY), ("F2", 11778, "0" * 64)):
            with self.assertRaises(ValueError):
                anchors(*args)

    def test_ordinary_sources_and_shifted_controls(self):
        # Reuse a few input rows to keep the synthetic test small.
        raw = [np.arange(16384, dtype="<u4") + j for j in range(4)] * 64
        sources = [
            dict(domain=d, id=j, source=sha256(r).hexdigest(), suffix=sha256(r[-256:]).hexdigest())
            for (d, j), r in zip(KEYS, raw, strict=True)
        ]
        docs = _ordinary(raw, sources)
        self.assertEqual(docs.shape, (256, 16384))
        self.assertFalse(docs.flags.writeable)
        with self.assertRaises(ValueError):
            docs.setflags(write=True)
        raw[0][0] = 999
        self.assertEqual(docs[0, 0], 0)
        sample = []
        for d in range(4):
            for j in range(4):
                row = docs[d * 64 + j]
                tail = np.arange(256, dtype="<u4")
                meta = dict(
                    domain=DOMAINS[d],
                    id=j,
                    suffix=sha256(tail).hexdigest(),
                    source=sha256(row[256:].tobytes() + tail.tobytes()).hexdigest(),
                )
                sample.append((meta, row[-3840:].tolist() + tail.tolist()))
        self.assertEqual(_shifted(docs, sample), tuple(k for k in KEYS if k[1] < 4))
        for i in (0, -1):
            sample[2][1][i] += 1
            with self.assertRaises(ValueError):
                _shifted(docs, sample)
            sample[2][1][i] -= 1
        sample[2][0]["id"] = 1
        with self.assertRaises(ValueError):
            _shifted(docs, sample)
        del docs
        with self.assertRaises(ValueError):
            _ordinary(raw, sources)

    def test_two_streams_and_exact_domain_means(self):
        from endpoint_correction import discrepancy

        scores = dict.fromkeys(SCORES, 3.0)
        scores["live_no_pointer"] = 4.0
        scores["state_only_no_pointer"] = 4.0
        rows = [dict(short=scores, long=scores)] * 256
        sources = [dict(short=dict(nll=3.0), long=dict(nll=3.0))] * 256
        expected = {k: dict(mean=x, by_domain=dict.fromkeys(DOMAINS, x)) for k, x in scores.items()}
        report = dict(
            summary=dict(losses=dict(short=expected, long=expected)),
            drift=discrepancy(rows, sources),
        )
        means = _means(rows, sources, report)
        self.assertEqual(means[0], dict(native=3.0, pointer_off=4.0))
        expected["live_no_pointer"]["by_domain"]["math"] += 1e-14
        with self.assertRaises(ValueError):
            _means(rows, sources, report)


class Resume(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "capture"
        docs = np.broadcast_to(np.arange(16, 272, dtype="<u4")[:, None], (256, 16384))
        self.panel = Panel(
            {"test": 1},
            docs,
            tuple(frame(i)["key"] for i in range(16, 272)),
            tuple(frame(i)["means"] for i in range(16, 272)),
            tuple(k for k in KEYS if k[1] < 4),
            tuple([i] * 4096 for i in range(16)),
            tuple(frame(i) for i in range(16)),
        )
        self.log = StringIO()
        self.calls = []
        self.load_count = 0

    def load(self):
        self.load_count += 1
        return "dummy"

    def advance(self, stop, receipt=None):
        def measure(net, key, seq):
            i = seq[0]
            self.assertEqual(net, "dummy")
            self.assertEqual(len(seq), 4096)
            self.assertEqual(frame(i)["key"], key)
            if i == stop:
                raise InterruptedError()
            self.calls.append(i)
            return frame(i)

        with redirect_stderr(self.log):
            return recording._continue(
                self.path,
                self.panel,
                receipt,
                check,
                emit,
                self.load,
                measure,
            )

    def interrupt(self, at, receipt=None):
        with self.assertRaises(InterruptedError):
            self.advance(at, receipt)
        return self.log.getvalue().splitlines()[-1].split("verified receipt=")[1]

    def test_repeated_interruptions_and_read_only_replay(self):
        pin = self.interrupt(0)
        pin2 = self.interrupt(9, pin)
        with self.assertRaises(ValueError):
            self.advance(None, pin)
        self.assertEqual(self.load_count, 2)
        pin3 = self.interrupt(16, pin2)
        pin4 = self.interrupt(106, pin3)
        with self.assertRaises(ValueError):
            recording._arrays(self.path, self.panel, pin4, check, False)
        end = self.advance(None, pin4)
        self.assertEqual(self.calls, list(range(272)))
        self.assertEqual(self.advance(None, end), end)
        self.assertEqual(self.load_count, 5)
        expected = sha256()
        for name in archive.FILES:
            content = (self.path / name).read_bytes()
            expected.update(f"{sha256(content).hexdigest()}  {name}\n".encode())
        self.assertEqual(expected.hexdigest(), end)
        # Exercise the public replay API with only the authenticated input boundary mocked.
        mod = ModuleType("shared_stages.capture")
        mod.validate = check
        with (
            patch.dict("sys.modules", {"shared_stages.capture": mod}),
            patch.object(recording, "_bind", return_value=(self.path, self.panel)),
            patch.object(recording, "_load", side_effect=AssertionError),
            patch.object(recording, "_continue", side_effect=AssertionError),
            patch.object(archive, "append", side_effect=AssertionError),
        ):
            args = (None, None, None, self.path, end)
            kw = dict(shared=None, primary=None, base=None)
            docs, keys, loss, common = recording.replay(*args, include_shared=True, **kw)
            self.assertIs(docs, self.panel.docs)
            self.assertEqual(keys, KEYS)
            self.assertEqual(common, self.panel.shared_keys)
            for k, offset in (("native", 17), ("pointer_off", 18)):
                self.assertEqual(loss[k].shape, (256, 256))
                self.assertEqual(loss[k].dtype, np.dtype("float64"))
                self.assertTrue(np.all(loss[k] == np.arange(offset, offset + 256)[:, None]))
                with self.assertRaises(ValueError):
                    loss[k].setflags(write=True)
            self.assertEqual(len(recording.replay(*args, **kw)), 3)
            with self.assertRaises(ValueError):
                recording.replay(*args[:-1], None, **kw)

    def test_interruption_between_link_and_readback(self):
        def kill(path, obj):
            emit(path, obj)
            raise InterruptedError()

        with redirect_stderr(self.log), self.assertRaises(InterruptedError):
            recording._continue(
                self.path,
                self.panel,
                None,
                check,
                kill,
                self.load,
                None,
            )
        pin = self.log.getvalue().splitlines()[-1].split("prepared receipt=")[1]
        self.interrupt(1, pin)
        self.assertEqual(self.calls, [0])

    def test_wrong_binding_and_unexpected_files(self):
        pin = self.interrupt(0)
        self.panel.header["test"] = True
        with self.assertRaises(ValueError):
            self.advance(None, pin)
        self.panel.header["test"] = 1
        (self.path / "junk").touch()
        with self.assertRaises(ValueError):
            self.advance(None, pin)
        self.assertEqual(self.load_count, 1)

    def test_external_integrity_before_loading(self):
        pin = self.interrupt(3)
        with self.assertRaises(FileExistsError):
            self.advance(None)
        file = self.path / "check-01.json"
        old = file.read_bytes()
        file.write_bytes(old.replace(b"2.0", b"3.0", 1))
        with self.assertRaises(ValueError):
            self.advance(None, pin)
        file.write_bytes(old)
        file.chmod(0o644)
        with self.assertRaises(ValueError):
            self.advance(None, pin)
        file.chmod(0o600)
        file.unlink()
        with self.assertRaises(ValueError):
            self.advance(None, pin)
        file.symlink_to("check-00.json")
        with self.assertRaises(ValueError):
            self.advance(None, pin)
        self.assertEqual(self.load_count, 1)

    def test_observer_exactness_and_native_means(self):
        r = frame(5)
        r["native"][0] -= 1
        r["native"][1] += 1
        with self.assertRaises(ValueError):
            self.panel.check(5, r, check)
        r = frame(19)
        r["pointer_off"] = [0.125] * 256
        r["means"]["pointer_off"] = 0.125
        with self.assertRaises(ValueError):
            self.panel.check(19, r, check)
        with self.assertRaises(ValueError):
            self.panel.check(21, frame(20), check)

    def test_unsafe_paths(self):
        source = self.path.parent / "source"
        source.mkdir()
        self.assertEqual(archive.locations(self.path, source), self.path)
        with self.assertRaises(ValueError):
            archive.locations(source / "out", source)
        with self.assertRaises(ValueError):
            archive.locations(source.parent, source)
        self.path.symlink_to(source, target_is_directory=True)
        with self.assertRaises(ValueError):
            archive.locations(self.path, source)

    def test_cli_replay_dispatch(self):
        argv = ["--replay", "--arm", "F2", "--step", "11778", "--boundary", BOUNDARY]
        for key in ("root", "pilot", "endpoint", "shared", "primary", "base", "private"):
            argv.extend(["--" + key, "unused"])
        with (
            patch.object(recording, "capture", side_effect=AssertionError),
            patch.object(recording, "replay") as replay,
            redirect_stderr(StringIO()),
            redirect_stdout(StringIO()) as out,
        ):
            with self.assertRaises(SystemExit):
                recording.main(argv)
            self.assertFalse(replay.called)
            recording.main(argv + ["--receipt", "a" * 64])
            self.assertEqual(out.getvalue().strip(), "a" * 64)
            replay.assert_called_once()
