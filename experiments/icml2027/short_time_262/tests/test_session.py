"""Two tiny, generated F2 requests. No reader files or evaluation cases."""

from unittest import TestCase

import numpy as np
import torch

from aligned_span import timeline
from aligned_span.stats import intervals
from prepared_incremental.tests.test_prepared import generated, ids
from reader_cost import stamp
from short_time_262.session import readers


class Tiny(TestCase):
    def test_two_reads_clean_commits_and_clocks(self):
        self.assertEqual(torch.get_num_threads(), 1)
        net = generated()
        config = {"S": (256, 2), "L": (512, 2)}
        runner = readers(config, 512, 768)
        x = ids(512)
        clean = np.random.default_rng(16).integers(0, 96, 576).tolist()
        for prefix, targets, repeat in ((x, x[48:112], True), (clean[:512], clean[512:], False)):
            for key, (n, _) in config.items():
                with self.subTest(repeat=repeat, key=key):
                    pair = runner.compare(net, key, prefix, targets, repeat)
                    native, ready = pair["native"], pair["prepared"]
                    self.assertEqual(native["trace"], ready["trace"])
                    self.assertEqual(native["timeline"], timeline(n, len(prefix)))
                    self.assertEqual(native["commits"], ready["commits"])
                    self.assertEqual(native["forward"]["table_casts"], 64)
                    self.assertEqual(ready["setup"]["table_casts"], 1)
                    self.assertEqual(ready["forward"]["weight_cast_values"], 0)
                    self.assertEqual(ready["result"]["observed"]["decode_queries"], 4)
                    self.assertEqual(set(native["projections"].values()), {2048})
                    self.assertEqual(set(ready["projections"].values()), {64})
                    self.assertEqual(native["storage"], ready["storage"])
                    for offset, item in zip((0, 32, 64), ready["storage"], strict=True):
                        self.assertEqual(item["neural"], n + offset)
                        self.assertEqual(item["continuation_ids"], len(prefix) + offset)
                        self.assertEqual(item["archived_id_bytes"], 4 * (n + offset))
                        self.assertEqual(item["archived_kv_bytes"], 64 * (n + offset))
                        self.assertEqual(item["page_index_bytes"], 6 * 2**20)
                    if repeat:
                        row = runner.timed(net, key, prefix, targets, stamp())
                        self.assertEqual(row["result"], ready["result"])
                        self.assertEqual(intervals(row["stamps"]), {c: row[c] for c in ("cpu", "wall")})
        self.assertFalse(any(m._forward_hooks for m in net.modules()))

    def test_reject_single_read_or_boundary_change(self):
        with self.assertRaises(ValueError):
            readers({"S": (256, 1), "L": (512, 2)}, 512, 768)
        with self.assertRaises(ValueError):
            readers({"S": (256, 2), "L": (512, 2)}, 512, 769)

    def test_commitments_and_full_length_continuation_only(self):
        from short_time_262 import INPUTS, PREFIX, WIDTH
        from short_time_262.run import generated as request
        from suffix_cache.index import Index

        for label in INPUTS:
            x, y = request(label)
            self.assertEqual((len(x), len(y)), (PREFIX, 64))
            index = Index(WIDTH)
            for q in x:
                index.append(q)
            for j, q in enumerate(y):
                self.assertEqual(index.lookup(), ((48+j, q, 16),) if label == "repeat" else ())
                index.append(q)
            self.assertEqual(len(index._postings), PREFIX-16 if label == "repeat" else PREFIX+60)
            del index

    def test_runner_and_independent_clock_reconstruction(self):
        from short_time_262.run import summarize
        from short_time_262.tests.test_replay import fixture

        data = fixture()
        self.assertEqual(summarize(data["trials"]), data["report"])

    def test_gate_precedes_any_loading(self):
        from pathlib import Path
        from unittest.mock import patch
        from short_time_262 import run
        from short_reader_262 import neural

        with patch.object(run, "admission", return_value={}), patch.object(run, "load") as load, \
                patch.object(neural, "_records", side_effect=ValueError("missing probe")):
            with self.assertRaisesRegex(ValueError, "missing probe"):
                run.authenticate(Path("dummy"), "x", "y", "z")
            load.assert_not_called()

    def test_reject_replaced_mapped_payload(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from short_time_262 import run
        from short_reader_262 import neural

        identity = {k: run.HEADER[k] for k in ("arm", "cycle", "seed", "step", "positions")}
        meta = dict(primary="a", extra="b", registration=run.HEADER["registration"], checkpoint="x",
                    boundary="y", chain="z", identity=identity, decisions=[])
        with patch.object(run, "admission", return_value=dict(primary="a", probe_131072="b")), \
                patch.object(neural, "_records", return_value=(meta, [], [])), \
                patch.object(run, "load", return_value=(SimpleNamespace(training=False), identity)), \
                patch.object(run, "signature", side_effect=[1, 1, 2]):
            _, _, _, unchanged = run.authenticate(Path("dummy"), "x", "y", "z")
            with self.assertRaisesRegex(ValueError, "mapped checkpoint"):
                unchanged()
