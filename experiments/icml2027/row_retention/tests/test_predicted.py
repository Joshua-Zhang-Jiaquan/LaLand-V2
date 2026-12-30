"""Frozen single-segment anchors and synthetic receipt perturbations only."""

from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from row_retention import predicted as p


DECODERS = ("diffusion", "ar")
SCHEDULES = ("native", "cast", "head", "both")
FIELDS = {
    "forward_matrix_flops",
    "backward_matrix_flops",
    "matrix_flops",
    "forward_casts",
    "replay_casts",
    "forward_tiles",
    "replay_tiles",
    "kv_bytes",
    "raw_bytes",
    "index_bytes",
}


class Counts(unittest.TestCase):
    def test_all_single_segment_observations(self):
        rows = json.loads(p.EVIDENCE.read_bytes())["metadata"]
        for decoder in DECODERS:
            for name in SCHEDULES:
                with self.subTest(decoder=decoder, schedule=name):
                    row = rows[decoder][name]
                    expected = p.expect(decoder, 1, name)
                    self.assertEqual(set(expected), FIELDS)
                    self.assertTrue(all(type(x) is int and x >= 0 for x in expected.values()))
                    for key in FIELDS - {
                        "forward_tiles",
                        "replay_tiles",
                        "kv_bytes",
                        "raw_bytes",
                        "index_bytes",
                    }:
                        self.assertEqual(expected[key], row[key])
                    for phase in ("forward", "replay"):
                        self.assertEqual(
                            [256] * expected[f"{phase}_tiles"], row[f"{phase}_projection_tiles"]
                        )

    def test_long_rows_replay_and_logical_payload(self):
        for decoder in DECODERS:
            unit = p.expect(decoder, 1, "native")
            chunks = 8 if decoder == "diffusion" else 16
            for n in (4, 16):
                native, cast, head, both = [p.expect(decoder, n, s) for s in SCHEDULES]
                tiles = n * chunks
                for i, row in enumerate((native, cast, head, both)):
                    self.assertEqual(
                        row["matrix_flops"],
                        row["forward_matrix_flops"] + row["backward_matrix_flops"],
                    )
                    self.assertEqual(row["forward_matrix_flops"], n * unit["forward_matrix_flops"])
                    self.assertEqual(row["kv_bytes"], n * 4194304)
                    self.assertEqual(row["raw_bytes"], n * 16384)
                    self.assertEqual(row["index_bytes"], 6291456)
                    self.assertEqual(row["forward_tiles"], tiles)
                    self.assertEqual(row["replay_tiles"], (2 if i < 2 else 1) * tiles)
                    self.assertEqual(row["forward_casts"], tiles if i == 0 else 1)
                    self.assertEqual(row["replay_casts"], 2 * tiles if i == 0 else 0)
                self.assertEqual(native["matrix_flops"], n * unit["matrix_flops"])
                self.assertEqual(native["matrix_flops"], cast["matrix_flops"])
                self.assertEqual(
                    cast["matrix_flops"] - head["matrix_flops"],
                    2 * tiles * 256 * 512 * (1536 + 248070),
                )
                self.assertGreater(head["matrix_flops"], both["matrix_flops"])
                self.assertEqual(both["matrix_flops"], 4 * both["forward_matrix_flops"])

    def test_unsupported_settings(self):
        for args in (
            ("AR", 1, "head"),
            ("ar", 1, "body"),
            ("ar", True, "cast"),
            ("ar", 4.0, "head"),
            ("diffusion", 0, "both"),
            ("diffusion", 2, "both"),
            ("ar", 17, "native"),
        ):
            with self.assertRaises(ValueError):
                p.expect(*args)

    def test_digest_and_independent_work_reconstruction(self):
        raw = p.EVIDENCE.read_bytes()
        with patch.object(p, "EVIDENCE") as evidence:
            evidence.read_bytes.return_value = raw + b" "
            with self.assertRaisesRegex(ValueError, "changed one-segment"):
                p.expect("ar", 4, "both")
        for name in SCHEDULES:
            changed = json.loads(raw)
            row = changed["metadata"]["diffusion"][name]
            # Keep the arithmetic sum unchanged but transfer a product between passes.
            row["forward_matrix_flops"] += 2
            row["backward_matrix_flops"] -= 2
            altered = (json.dumps(changed, sort_keys=True, separators=(",", ":")) + "\n").encode()
            with (
                patch.object(p, "EVIDENCE") as evidence,
                patch.object(p, "RECEIPT", sha256(altered).hexdigest()),
            ):
                evidence.read_bytes.return_value = altered
                with self.assertRaisesRegex(ValueError, "matrix accounting"):
                    p.expect("diffusion", 16, "native")
