"""Small real CPU integration check. Run separately on a quiet host."""

import json
import os
import unittest


@unittest.skipUnless(os.getenv("GATE_COST_CPU_TEST") == "1", "opt-in CPU integration")
class TestTiming(unittest.TestCase):
    def test_cpu_integration(self):
        import torch
        from gate_cost import benchmark, plan

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        out = benchmark.run(documents=2, repeats=6)
        assert len(out["correctness_sha256"]) == 64
        assert len(out["observations"]) == 2
        for i, row in enumerate(out["observations"]):
            proof = row["proof"]
            assert proof["different_pairs"]["read_256"] == {
                "contiguous_vs_lexical": 4,
                "cued_vs_lexical": 2,
                "cued_vs_contiguous": 2,
            }
            for w in plan.WORKLOADS:
                assert [r["order"] for r in row["trials"][w]] == plan.orders(i, w, 6)
                assert len(set(proof["rank_sha256"][w].values())) == 3
                for entry in row["trials"][w]:
                    assert all(0 < t for pair in entry["times"].values() for t in pair.values())
        json.dumps(out, allow_nan=False)
