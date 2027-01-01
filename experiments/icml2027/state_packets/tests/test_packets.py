"""Small generated native bundles and simulated long-width schedules. No training files."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import data
import state_packets as p
from state_packets import Packets, inventory
from training import config


def row(n, j):
    ans = [[n - 2048 + i * 128 + 96, n - 2048 + i * 128 + 100] for i in range(16)] if j < 4 else []
    return dict(
        task="span" if ans else "plain",
        answers=ans,
        annotations=[
            dict(answer=answer, query_start=answer[0] - 8, evidence=[64]) for answer in ans
        ],
    )


def bundle(d, n):
    d.mkdir()
    tokens = np.arange(16 * n, dtype="<u4").reshape(16, n) % 248070
    tokens.tofile(d / "tokens.u32")
    data.save(d / "rows.json", [row(n, j) for j in range(16)])
    release = dict(
        tokens=data.sha(d / "tokens.u32"),
        rows=data.sha(d / "rows.json"),
        width=n,
        count=16,
        positions=n * 16,
        tokenizer=data.TOKENIZER,
        tasks={"span": 4, "plain": 12},
        dev=None,
    )
    data.save(d / "release.json", release)
    return data.sha(d / "release.json")


def pins():
    return {k: p.sha(k.encode()) for k in p._LAYOUT}


def known(values):
    return patch.object(config, "INVENTORY", p.sha("".join(values.values()).encode()))


class Stored(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve() / "part-10883"
        self.n = 4096
        self.sha = bundle(self.d, self.n)

    def opened(self):
        return p._packet(self.d, self.sha, self.n, 16)

    def test_native(self):
        ref = data.Bundle(self.d)
        item, sha = self.opened()
        self.assertEqual(sha, self.sha)
        self.assertIs(type(item), data.Bundle)
        self.assertEqual(ref.info, item.info)
        self.assertEqual(ref.rows, item.rows[:])
        self.assertEqual(ref.rows[-1], item.rows[-1])
        for j in range(16):
            for x, y in zip(ref.get(j), item.get(j), strict=True):
                np.testing.assert_array_equal(x, y)
        self.assertIsInstance(ref.x, np.memmap)
        p.evidence(item.rows[:], self.n, {})
        (self.d / "tokens.u32").unlink()
        self.assertEqual(item.get(0)[0][31], 31)

    def test_snapshot(self):
        item, _ = self.opened()
        with self.assertRaises(ValueError):
            item.x.setflags(write=True)
        with self.assertRaises(TypeError):
            item.info["tasks"]["span"] = 99
        item.rows[0]["answers"].clear()
        item.rows[:2][0]["annotations"][0]["evidence"][0] = 999
        self.assertEqual(len(item.rows[0]["answers"]), 16)
        self.assertEqual(item.rows[0]["annotations"][0]["evidence"], [64])
        with (self.d / "tokens.u32").open("r+b") as stream:
            stream.write(b"changed!")
        self.assertEqual(item.x[0, 0], 0)
        with self.assertRaisesRegex(ValueError, "changed data"):
            self.opened()

    def test_release(self):
        src = self.d / "release.json"
        info = json.loads(src.read_bytes())
        for field, value in (
            ("width", True),
            ("count", 16.0),
            ("positions", 0),
            ("tokenizer", "x"),
            ("dev", "constructed"),
            ("tasks", {"plain": 16}),
        ):
            data.save(src, {**info, field: value})
            with self.assertRaises(ValueError):
                self.opened()
            with self.assertRaises(ValueError):
                p._packet(self.d, data.sha(src), self.n, 16)

    def test_rows_and_truncation(self):
        src = self.d / "rows.json"
        prior = src.read_bytes()
        src.write_bytes(prior + b" ")
        with self.assertRaisesRegex(ValueError, "changed data"):
            self.opened()
        src.write_bytes(prior)
        (self.d / "tokens.u32").write_bytes(b"1234")
        with self.assertRaisesRegex(ValueError, "file type or size"):
            self.opened()

    def test_redirects(self):
        redirect = self.d.parent / "elsewhere"
        redirect.symlink_to(self.d, target_is_directory=True)
        with self.assertRaises(OSError):
            p._packet(redirect, self.sha, self.n, 16)
        src = self.d / "rows.json"
        copy = src.rename(self.d / "unchanged")
        src.symlink_to(copy)
        with self.assertRaises(OSError):
            self.opened()
        src.unlink()
        os.link(copy, src)
        with self.assertRaises(ValueError):
            self.opened()
        src.unlink()
        os.mkfifo(src)
        with self.assertRaises(ValueError):
            self.opened()

    def test_native_input_signatures(self):
        from state_loop.recipe import Recipe, design
        from state_packets.native import observe

        self.d = self.d.parent / "wide"
        self.n = 131072
        self.sha = bundle(self.d, self.n)
        packet, _ = self.opened()
        at = p.obs.Address(self.n, 10883, 10883, 0, self.sha)
        expected = [p.obs.expected(packet, at, rank) for rank in range(8)]
        self.assertEqual(observe(packet, at, Recipe(**design("P1", 11002))), expected)
        self.assertEqual(observe(packet, at, Recipe(**design("D2", 11002))), expected)
        with self.assertRaisesRegex(ValueError, "row seed"):
            observe(
                packet,
                at,
                SimpleNamespace(seed=43, model="research", architecture={"decoder": "ar"}),
            )

    def test_generated_rank(self):
        self.d = self.d.parent / "larger"
        self.n = 131072
        self.sha = bundle(self.d, self.n)
        value, _ = self.opened()
        at = p.obs.Address(self.n, 10883, 10883, 0, self.sha)
        ref = data.Bundle(self.d)
        for rank in range(8):
            self.assertEqual(p.obs.expected(value, at, rank), p.obs.expected(ref, at, rank))


class Schedule(unittest.TestCase):
    def test_inventory(self):
        values = pins()
        with TemporaryDirectory() as root, known(values):
            base = Path(root).resolve()
            for name in values:
                (base / name).mkdir()
                (base / name / "release.json").write_bytes(name.encode())
            (base / "long-dev").symlink_to("missing")
            self.assertEqual(inventory(base), values)
            (base / "screen/release.json").write_text("other")
            with self.assertRaises(ValueError):
                inventory(base)

    def test_unauthorized(self):
        values = pins()
        with known(values):
            with self.assertRaises(ValueError):
                Packets("/", 65536, values)
            with self.assertRaises(ValueError):
                Packets("/", 131072, {**values, "long-dev": "f" * 64})
            with self.assertRaises(ValueError):
                Packets("/", 131072, {**values, "screen": "f" * 64})
            source = Packets("/", 131072, dict(reversed(list(values.items()))))
            for name in ("../part-10883", "long-dev", "screen", "part-11395", "part-11011", None):
                with self.assertRaisesRegex(ValueError, "outside"):
                    source(name)
            with patch.object(p, "_packet", return_value="called") as read:
                self.assertEqual(source("part-10883"), "called")
                read.assert_called_once_with(
                    Path("/part-10883"), values["part-10883"], 131072, 1024
                )
            values["part-10883"] = "bad"
            self.assertNotEqual(source.releases["part-10883"], "bad")

    def test_curriculum(self):
        values = pins()
        for width, num in ((131072, 2), (262144, 4), (524288, 8)):
            with known(values):
                source = Packets("/", width, values)
            visited = []

            def opened(_, name):
                visited.append(name)
                _, w, b, count = p._LAYOUT[name]
                return (
                    SimpleNamespace(
                        path=Path(name),
                        info=dict(width=w, count=b * count),
                        rows=[row(w, j) for j in range(b)] * count,
                    ),
                    values[name],
                )

            def expected(packet, at, rank):
                self.assertEqual(at.width, packet.info["width"])
                return [p.sha(f"{at.step}.{rank}".encode()), [64 if rank < 4 else 0, 0]]

            with (
                patch.object(Packets, "__call__", opened),
                patch.object(p.obs, "expected", expected),
            ):
                sequence, summary = source.prepare()
            self.assertEqual(tuple(visited), source.names)
            self.assertEqual(len(visited), num)
            self.assertEqual(len(sequence), 120)
            self.assertEqual(sequence[-1][0].step, p.m.START[width] + 120)
            self.assertEqual(summary, p.obs.sampler(sequence))
            with self.assertRaises(ValueError):
                p.obs.sampler(sequence[::-1])
