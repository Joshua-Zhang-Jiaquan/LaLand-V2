"""No model or external inputs are required to test the local receipt reader."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from passage_overlap import BASES, EDIT, run


class Archive(TestCase):
    def test_scores(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "doc-0003"
            folder.mkdir()
            f = folder / "scores.npz"
            doc = np.arange(16384, dtype=np.uint32)
            expected = {k: np.arange(256, dtype=np.float64) / (i+1)
                        for i, k in enumerate(BASES)}
            np.savez(f, **{k + ".loss": v for k, v in expected.items()})
            stamp = dict(index=3, pivot=None, input_digest=sha256(doc.tobytes()).hexdigest(),
                         binding="binding", scored=sha256(f.read_bytes()).hexdigest())
            old = {"bindings": "binding"}
            scores = run._original(root, old, 3, doc, stamp)
            for k in BASES:
                np.testing.assert_array_equal(scores[k], expected[k])
            for i, x in ((4, doc), (3, doc[::-1])):
                with self.assertRaises(ValueError):
                    run._original(root, old, i, x, stamp)
            f.write_bytes(b"bad file")
            with self.assertRaises(ValueError):
                run._original(root, old, 3, doc, stamp)

    def test_complete_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "binding.json").write_bytes(b"abc")
            digest = sha256()
            for tag in ([f"change-{t:03d}" for t in EDIT] + [f"doc-{i:04d}" for i in range(64)]):
                data = json.dumps(dict(label=tag)).encode()
                (root / tag).mkdir()
                (root / tag / "record.json").write_bytes(data)
                digest.update(sha256(data).digest())
            old = dict(inputs=digest.hexdigest(), bindings=sha256(b"abc").hexdigest(), replayed=71)
            docs = run._receipts(root, old)
            self.assertEqual(len(docs), 64)
            self.assertEqual(docs[2], {"label": "doc-0002"})
            (root / "change-123/record.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "unmatched"):
                run._receipts(root, old)

    def test_reject_different_schedule(self):
        with TemporaryDirectory() as temp:
            f = Path(temp) / "input.npy"
            np.save(f, np.full((4, 16, 16384), 7, np.int32))
            with self.assertRaisesRegex(ValueError, "inventory"):
                run._histories(f, {})
