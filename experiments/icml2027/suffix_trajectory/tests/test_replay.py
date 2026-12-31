"""Exercise original replay wiring using only generated reports, IDs and scores."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from suffix_trajectory import __main__ as task, LAYOUT


def pin(label):
    return hashlib.sha256(str(label).encode()).hexdigest()


def source(step):
    return dict(
        binding=dict(
            version="example",
            split="training",
            not_before=10883,
            seed=42,
            inputs=original.packet.INPUTS,
            reader="fixture",
            sources="fixture",
            precision="cpu-bf16",
            numpy="fixture",
            torch="fixture",
            step=step,
            profile=pin(step),
            gate_chains={} if step == 8954 else {arm: pin(arm) for arm in ("F1", "F2", "H1", "H2")},
            checkpoints={arm: pin((step, arm)) for arm in ("F1", "F2")},
        ),
        receipt=pin(("receipt", step)),
        address_digest=pin("pages"),
        redirect_digest=pin("cues"),
        redirects={"original": 3, "swapped": 1},
    )


def write(path, report):
    path.write_text(task.canonical(report))
    return task.sha(path)


def cache(ids, base):
    # Tiny stand-in for the sparse scan. Keep the real token arithmetic and summary path.
    late = base["F2_native16"][0, 0] == 2
    values = np.ones((110, 4, 3, 256))
    values[:, 2, 2] = 0.5 if late else 0.75
    hits = np.zeros((110, 256), dtype=bool)
    return (
        {key: original.measures(x, values, hits) for key, x in base.items()},
        dict(
            max_abs_loss=0.0, max_abs_product_residual=0.0, history_count=440, paths=1760, changed=2
        ),
    )


def setUpModule():
    global original, same
    original, same = task.originals()


class Replay(unittest.TestCase):
    def test_incompatible_cohorts(self):
        early = source(8954)
        for key in ("inputs", "reader", "sources", "not_before", "profile", "gate_chains"):
            late = source(10882)
            late["binding"][key] = (
                early["binding"][key] if key in ("profile", "gate_chains") else None
            )
            with self.subTest(key=key), self.assertRaises(ValueError):
                same(early, late)
        for key in ("receipt", "address_digest", "redirect_digest", "redirects"):
            late = source(10882)
            late[key] = early[key] if key == "receipt" else None
            with self.subTest(key=key), self.assertRaises(ValueError):
                same(early, late)

    def test_end_to_end_with_generated_sources(self):
        def links(step):
            return [
                folder / f"{step}-{part}" for part in ("private", "profile", "source", "history")
            ]

        def recover(root, pilot, private, step, profile, expected, receipt, replay):
            self.assertIs(replay, True)
            self.assertEqual(private, links(step)[0])
            self.assertEqual(profile, links(step)[1])
            self.assertEqual(expected, pin(step))
            self.assertEqual(receipt, source(step)["receipt"])
            calls.append(step)
            x = np.broadcast_to(np.float64(1 if step == 8954 else 2), (110, 8, 2, 256))
            return source(step), dict(F1=x, F2=x), [d for d, n in LAYOUT for _ in range(n * 2)]

        def read(path, digest):
            if path == original.packet.HERE / "inputs.json":
                self.assertEqual(digest, original.packet.INPUTS)
                return {"fixture": True}
            return task.read(path, digest)

        def select(pilot):
            item = int(drift and calls[-1] == 10882).to_bytes(4, "little") * 65536
            return {"fixture": True}, [item] * 110, None

        with (
            TemporaryDirectory() as temp,
            patch.object(original.packet, "recover", recover),
            patch.object(original.packet.inputs, "select", select),
            patch.object(original, "read", read),
            patch.object(original, "paths", cache),
            patch.object(original, "FIRST", pin(task.canonical(source(8954)))),
        ):
            folder = Path(temp)
            calls = []
            drift = False
            expected = []
            for step in task.STEPS:
                private, profile, report, history = links(step)
                timestamp = write(report, source(step))
                measured, _ = original.run(
                    root=None,
                    pilot=None,
                    step=step,
                    folder=private,
                    profile=profile,
                    profile_pin=pin(step),
                    report=report,
                    expected=timestamp,
                )
                expected.append(write(history, measured))
            paths = list(zip(*(links(s) for s in task.STEPS), strict=True))
            with patch.object(task, "EARLY", expected[0]):
                calls.clear()
                report = task.checked(None, None, *paths, expected)
                self.assertEqual(calls, list(task.STEPS))
                self.assertFalse(report["eligible_for_selection"])
                self.assertEqual(
                    report["results"]["F2_native16"]["all"]["posterior_length"]["mean"], 0.25
                )
                self.assertNotIn(temp, task.canonical(report))
                with self.assertRaises(ValueError):
                    task.checked(None, None, *paths, expected[::-1])
                drift = True
                with self.assertRaisesRegex(ValueError, "ordered token histories"):
                    task.checked(None, None, *paths, expected)
                drift = False
                modified = json.loads(history.read_text())
                modified["scores"]["F1_native16"]["first"]["fixed_gain"]["mean"] = 3.0
                expected[1] = write(history, modified)
                with self.assertRaisesRegex(ValueError, "exact replay"):
                    task.checked(None, None, *paths, expected)
                modified["audit"]["changed"] = 7
                expected[1] = write(history, modified)
                with self.assertRaisesRegex(ValueError, "lookup activity"):
                    task.checked(None, None, *paths, expected)
