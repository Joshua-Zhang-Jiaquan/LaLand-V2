"""Cross-check configured decoder dimensions without constructing large models."""

from types import SimpleNamespace
from unittest import TestCase

from row_projection.traffic import geometry, check_model
from state_loop import model


class Geometry(TestCase):
    def test_configuration_inventory(self):
        for arm in ("P1", "D1", "P2", "D2"):
            for size, tiny, masters, elements in (
                ("tiny", True, 16, 36864),
                ("200m", False, 112, 134676480),
            ):
                c = model.preset(arm, size)
                spec = check_model(c, tiny)
                self.assertEqual(
                    (spec["masters"], spec["elements"]), (masters, elements)
                )
                self.assertEqual(spec["retained_payload_bytes"], elements * 2)
                for change in (
                    {"hierarchy": True},
                    {"decoder": "unexpected"},
                    {"n_heads": 5},
                    {"encoder_layers": c.denoiser_layers, "denoiser_layers": 9},
                    {
                        "ffn": c.ffn + c.denoiser_layers,
                        "body_ffn": c.body_ffn - c.encoder_layers,
                    },
                ):
                    changed = SimpleNamespace(**{**vars(c), "dh": c.dh, **change})
                    with self.assertRaises(ValueError):
                        check_model(changed, tiny)
            with self.assertRaises(ValueError):
                check_model(model.preset(arm, "1b"), False)

    def test_conversions_and_bytes_are_per_rank(self):
        for width, tiny, cuts, masters, rows, elements in (
            (256, True, 4, 16, 4, 36864),
            (288, True, 5, 16, 4, 36864),
            (131072, False, 32, 112, 2, 134676480),
            (262144, False, 64, 112, 2, 134676480),
            (524288, False, 128, 112, 2, 134676480),
        ):
            spec = geometry(width, tiny=tiny)
            self.assertEqual(spec["rows"], rows)
            self.assertEqual(spec["segments"], cuts)
            self.assertEqual(spec["baseline_casts"], rows * cuts * masters * 2)
            self.assertEqual(spec["cache_casts"], rows * masters)
            self.assertEqual(spec["fp32_derivatives"], rows * cuts * masters)
            removed = elements * rows * (2 * cuts - 1)
            self.assertEqual(spec["omitted_master_read_bytes"], 4 * removed)
            self.assertEqual(spec["omitted_cast_write_bytes"], 2 * removed)

    def test_scope(self):
        for width, tiny in (
            (524288, True),
            (256, False),
            (256, 1),
            (288.0, True),
            (65536, False),
        ):
            with self.assertRaises(ValueError):
                geometry(width, tiny=tiny)
