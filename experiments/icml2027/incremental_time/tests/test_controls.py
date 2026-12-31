"""Exercise the full timing and dense audit paths on generated tiny inputs."""

import numpy as np
import torch
from confirmation_training.binding import bind
from read_incremental.tests.test_session import student, tiny, ids
from incremental_time import run
from incremental_time.audit import compare


def test_raw_timing_repeat_and_control():
    net = student()

    def view(cls):
        return lambda model, seq, key: tiny(
            cls, model, seq, key, retained=128 if key == "A" else 256
        )

    measured = []

    def inspect(kv, counts):
        live = sum(t.untyped_storage().nbytes() for pair in kv for t in pair)
        assert counts["block_kv_bytes"] == live > 0
        measured.append(live)

    trial = bind(
        # This generated network uses fewer layers and heads.
        run.run_one,
        Original=view(run.Original),
        Incremental=view(run.Incremental),
        CONFIG={"A": (128, 1), "D": (256, 2)},
        PREFIX=256,
        audit_scratch=inspect,
    )
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        x = ids(256)
        y = x[48:112]
        other = np.random.default_rng(16).integers(0, 96, 320).tolist()
        for pair in ("AB", "CD"):
            for xs, ys, repeat in ((x, y, True), (other[:256], other[256:], False)):
                out = []
                for key in pair:
                    s, r = trial(net, key, xs, ys, trace=True, repeat=repeat)
                    assert s["work"]["blocks"] == 2
                    assert s["work"]["commits"] == 2
                    out.append(r)
                    if repeat:
                        t, events = trial(net, key, xs, ys)
                        assert s == t
                        assert min(events["cpu"]) > 0 and min(events["wall"]) > 0
                summary = compare(*out)
                assert summary["targets"] == 64
                assert summary["greedy_changes"] == 0
                assert summary["pointer_support_changes"] == 0
                assert summary["max_base_tv"] < 0.00001
    assert len(measured) == 8
