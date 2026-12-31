"""Fabricated clocks only. No checkpoint, Torch or reader invocation."""

from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cast_control import ORDERS, POLICIES, binding, summarize
from cast_control.verify import render, replay
from cast_control import run
from restart_audit import digest


class Archive:
    """In-memory stand-in. Never serialize synthetic evidence to disk."""

    def __init__(self, raw):
        self.raw = raw
        self.pin = sha256(raw).hexdigest()

    def is_file(self):
        return True

    def is_symlink(self):
        return False

    def read_bytes(self):
        return self.raw


def archive(data, seal=True):
    if seal:
        data["receipt"] = digest(
            {k: data[k] for k in ("binding", "runtime", "warmup", "measured")}
        )
    return Archive(json.dumps(data).encode())


def load(obj):
    return replay(obj, obj.pin)


class Control(unittest.TestCase):
    def setUp(self):
        b = binding()
        sig = b["observed"]["signature"]

        def group(order, i):
            u = {"U": 8, "R": 1, "T": i}
            return [
                dict(key=k, cpu=[1, 2, u[k]], wall=[2, 4, 2 * u[k]], signature=sig)
                for k in order
            ]

        warm = group(POLICIES, 999)
        rows = [group(k, i) for i, k in enumerate(ORDERS, 1)]
        self.data = dict(
            binding=b,
            warmup=warm,
            measured=rows,
            runtime={k: "test" for k in ("python", "torch", "numpy", "capability")},
            report=summarize(warm, rows, sig),
        )

    def test_balance_including_warm_predecessor(self):
        self.assertEqual(len(set(ORDERS)), 6)
        for column in zip(*ORDERS):
            self.assertEqual(Counter(column), Counter("UUTTRR"))
        s = POLICIES[-1] + "".join(ORDERS)
        self.assertEqual(
            Counter(zip(s, s[1:])),
            Counter({(a, b): 3 for a in POLICIES for b in POLICIES if a != b}),
        )

    def test_stages_and_pairs(self):
        out = load(archive(self.data))
        total = out["cpu"]["total"]
        self.assertEqual(
            total["paired"]["T_over_R"],
            dict(
                values=[1.0, 1.25, 1.5, 1.75, 2.0, 2.25],
                median=1.625,
                minimum=1.0,
                maximum=2.25,
            ),
        )
        self.assertEqual(
            out["cpu"]["first_including_prefill"]["nanoseconds"]["U"]["median"], 3
        )
        self.assertEqual(out["wall"]["next63"]["nanoseconds"]["T"]["maximum"], 12)
        # Median of paired ratios, distinguishable from ratio of medians.
        self.assertAlmostEqual(
            out["wall"]["next63"]["paired"]["U_over_T"]["median"], (8 / 3 + 8 / 4) / 2
        )
        text = StringIO()
        with redirect_stdout(text):
            render(out)
        self.assertEqual(text.getvalue().count("| Whole request |"), 2)

    def test_external_hash_duplicate_keys_and_receipt(self):
        good = archive(self.data)
        with self.assertRaisesRegex(ValueError, "hash"):
            replay(good, "0" * 64)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load(Archive(b'{"binding":null,' + good.raw[1:]))
        self.data["warmup"][0]["cpu"][2] += 1
        with self.assertRaisesRegex(ValueError, "receipt"):
            load(archive(self.data, False))

    def test_integrity_and_score_drift(self):
        for k in (
            "checkpoint",
            "reference",
            "fixture",
            "design",
            "code",
            "dependencies",
        ):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "workload"):
                load(
                    archive(
                        dict(self.data, binding={**self.data["binding"], k: "wrong"})
                    )
                )
        self.data["report"]["cpu"]["total"]["paired"]["T_over_R"]["median"] += 1
        with self.assertRaisesRegex(ValueError, "estimates"):
            load(archive(self.data))

    def test_signature_order_and_warmup(self):
        warm = self.data["warmup"]
        for wrong in (
            warm[:-1],
            warm[::-1],
            [dict(warm[0], signature="drift"), *warm[1:]],
        ):
            with self.assertRaises(ValueError):
                load(archive(dict(self.data, warmup=wrong)))
        rows = self.data["measured"]
        for wrong in (rows[:-1], rows[::-1], [rows[0], *rows[:-1]]):
            with self.assertRaises(ValueError):
                load(archive(dict(self.data, measured=wrong)))
        rows[-1][-1]["signature"] = "drift"
        with self.assertRaisesRegex(ValueError, "parity"):
            load(archive(self.data))

    def test_clean_collector_schedule(self):
        # Inject tiny fake dependencies without importing any model runtime.
        sig = "tiny"
        fixture = ([1, 2], [3])
        identity = dict(
            checkpoint="tiny", fixture=digest(fixture), observed=dict(signature=sig)
        )
        calls = []

        def trial(net, key, x, y, expected):
            self.assertIs(net, sentinel)
            self.assertEqual((x, y), fixture)
            self.assertEqual(expected, identity["observed"])
            calls.append(key)
            return dict(key=key, signature=sig, cpu=[1, 2, 3], wall=[2, 4, 6])

        sentinel = object()
        stub = SimpleNamespace
        modules = dict(
            numpy=stub(__version__="test"),
            torch=stub(
                __version__="test",
                is_autocast_enabled=lambda _: False,
                is_inference_mode_enabled=lambda: False,
                backends=stub(cpu=stub(get_cpu_capability=lambda: "test")),
            ),
            decoder_checks=stub(run=stub(CK="tiny", model_for=lambda _: sentinel)),
            reader_cost=stub(fixture=lambda: fixture),
            reader_cast=stub(
                run=stub(reference=lambda *_: identity["observed"], trial=trial)
            ),
        )
        with (
            patch.dict(sys.modules, modules),
            patch.object(run, "binding", return_value=identity),
            redirect_stderr(StringIO()),
        ):
            result = run.collect(None)
        self.assertEqual("".join(calls), POLICIES + "".join(ORDERS))
        self.assertEqual(
            result["report"]["cpu"]["total"]["paired"]["T_over_R"]["median"], 1.0
        )

    def test_clock_validation(self):
        for bad in (
            [1, 1],
            [0, 1, 1],
            [-1, 1, 1],
            [True, 1, 1],
            [1.0, 1, 1],
            [1, 1, 2**63],
        ):
            self.data["measured"][2][2]["wall"] = bad
            with self.assertRaisesRegex(ValueError, "nanoseconds"):
                load(archive(self.data))


if __name__ == "__main__":
    unittest.main()
