"""Small integer counters only. No model, compiler, arrays or source records."""

import json
from unittest import TestCase

from sketch_speed_tables import render
from sketch_speed_tables._check import ARMS, CLOCKS, DOMAINS, MODES, PAIRS, PHASES, _LIMITS


def generated():
    """Four equal-sized domain groups and an intentionally slower wall clock."""
    order = []
    for i in range(16):
        b, d = divmod(i, 4)
        shift = (b+d) % 4
        row = []
        for arm in ARMS[shift:] + ARMS[:shift]:
            start_r = (b + int(d >= 2) + int(arm in ("features", "both"))) % 2
            row.extend(f"{arm}/{p}" for p in ("RS" if start_r else "SR"))
        order.append(row)
    memory = dict(shared_layout=dict(index_bytes=7424072, index_array_bytes=7424048,
                                     resolver_bytes=992280, fixed_bytes=2314544),
                  state_input=20971520, dictionary_range=[10240, 122880],
                  added_persistent_array_bytes=0, projected_input_block=1310720,
                  projection_output_block=131072, retained_arrays=dict(S=343296, R=814336),
                  packed_max_arrays=dict(S=18668, R=26220))
    policies, discordant = {}, []
    for m in MODES:
        calls = dict.fromkeys(PHASES, 16*256)
        calls.update(init=16, trace_setup=16, release=16, prefill=16*63, prompt_projection=16*63)
        if m == "S":
            calls.update(feedback=0, second_features=0, second_prediction=0, second_retrieval=0)
        timings, domain, changes = {}, {}, {}
        for a in ARMS:
            times = {}
            for c in CLOCKS:
                # Values in ms per request within each domain.
                factors = dict(original=[10]*4, projection=[8]*4, features=[6]*4,
                               both=[4, 4, 6, 6] if c != "wall" else [20]*4)
                domain[a, c] = factors[a]
                value = sum(factors[a])*4*10**6
                phases = calls.copy()
                phases["prefill"] += value-sum(phases.values())
                ticks = dict.fromkeys(calls, 0)
                if (a, m, c) == ("both", "S", "thread"):
                    ticks["init"] = 1
                times[c] = dict(total_ns=value, ms_per_request=value/16e6,
                                phase_ns=phases, zero_ticks=ticks)
            timings[a] = dict(times=times, calls=calls.copy())
        for a, b in PAIRS:
            key = a+"_to_"+b
            comparison = {}
            for c in CLOCKS:
                left, right = domain[a, c], domain[b, c]
                ratios = {d: x/y for d, x, y in zip(DOMAINS, left, right)}
                comparison[c] = dict(speedup=sum(left)/sum(right),
                                     saved_ms_per_request=(sum(left)-sum(right))/4,
                                     wins=4*sum(x > 1 for x in ratios.values()),
                                     ties=4*sum(x == 1 for x in ratios.values()),
                                     domain_speedup=ratios)
            changes[key] = dict(clocks=comparison, discordant=b == "both")
            if b == "both":
                discordant.append((m, key))
        policies[m] = dict(timings=timings, changes=changes,
                           interaction_ms_per_request=dict(cpu=1., thread=1., wall=16.))
    return dict(documents=16, requests=128, targets_per_cell=4096, prompt_rows=258048,
                eligible_prompt_rows=240000, order=order, primary_sha256="0"*64,
                manifest_sha256="1"*64, records_sha256="2"*64, source="3"*64,
                audit_maxima=dict(max_abs_law=1e-15, max_abs_nll=1e-12), policies=policies,
                zero_ticks=dict(cpu=0, thread=1, wall=0), memory_bytes=memory,
                discordant=discordant, limits=list(_LIMITS))


class Tables(TestCase):
    def test_units_direction_and_domain(self):
        out = render(generated())
        for text in ("| S | both | 5.000000 | 5.000000 | 20.000000 |",
                     "| S | original | both | 2.000000 | 5.000000 | 16 | 0 | 0 |",
                     "| R | features | both | 1.200000 | 1.000000 | 8 | 8 | 0 |",
                     "| S | original | both | 0.500000 | -10.000000 | 0 | 0 | 16 |",
                     "| S | original | both | 2.500000 | 2.500000 | 1.666667 | 1.666667 |",
                     "| R | 1.000000 | 1.000000 | 16.000000 |",
                     "Direction warning", "Timing warning", "240,000 of 258,048", "343296",
                     "814336", "18668", "26220", "20971520", "1e-12", "neural work"):
            self.assertIn(text, out)
        self.assertEqual(out.count("| `init` | 16 |"), 8)
        self.assertEqual(out.count("| `feedback` | 0 |"), 4)
        self.assertEqual(out.count("| `feedback` | 4096 |"), 4)
        self.assertIn("| `init` | 16 | 0.000016 | 0 | 0.000016 | 1 | 0.000016 | 0 |", out)
        self.assertEqual(out.count("<details>"), out.count("</details>"))

    def test_aligned_clocks_without_unresolved_calls(self):
        s = generated()
        s["memory_bytes"]["state_input"] *= 2
        s["zero_ticks"]["thread"] = 0
        s["discordant"] = []
        for p in s["policies"].values():
            for cell in p["timings"].values():
                cell["times"]["thread"]["zero_ticks"]["init"] = 0
                cell["times"]["wall"] = cell["times"]["cpu"]
            for change in p["changes"].values():
                change["clocks"]["wall"] = change["clocks"]["cpu"]
                change["discordant"] = False
            p["interaction_ms_per_request"]["wall"] = 1.
        out = render(s)
        self.assertIn("All three clocks agree", out)
        self.assertIn("FP32", out)
        self.assertNotIn("warning", out)

    def test_json_roundtrip_and_no_mutation(self):
        s = generated()
        before = json.dumps(s, sort_keys=True)
        result = render(s)
        self.assertEqual(render(json.loads(before)), result)
        self.assertEqual(json.dumps(s, sort_keys=True), before)
        self.assertTrue(result.endswith("\n"))

    def test_reject_inconsistent_measurements(self):
        for path, replacement in (
            ("requests", 64), ("order", []), ("discordant", []), ("primary_sha256", "secret"),
            ("audit_maxima.max_abs_nll", 2e-12), ("memory_bytes.retained_arrays.S", 4),
            ("memory_bytes.packed_max_arrays.R", 42), ("memory_bytes.state_input", True),
            ("eligible_prompt_rows", -1), ("zero_ticks.thread", 2), ("limits", []),
            ("policies.S.timings.both.calls.feedback", 1),
            ("policies.S.timings.both.times.thread.phase_ns.init", 0),
            ("policies.R.timings.both.times.cpu.ms_per_request", 8.),
            ("policies.R.interaction_ms_per_request.cpu", -1.),
            ("policies.R.changes.original_to_both.clocks.wall.speedup", 2.),
            ("policies.S.changes.features_to_both.clocks.cpu.ties", 9),
            ("policies.S.changes.original_to_both.clocks.thread.domain_speedup.QA", float("nan")),
        ):
            s = generated()
            node = s
            *parents, key = path.split(".")
            for parent in parents:
                node = node[parent]
            node[key] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                render(s)

    def test_reject_private_payload(self):
        s = generated()
        s["records"] = [{"case": "private"}]
        with self.assertRaises(ValueError):
            render(s)
