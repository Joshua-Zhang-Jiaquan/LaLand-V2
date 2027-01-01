"""Synthetic report tests. The verifier uses only the Python standard library."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import aligned_span
import boundary_snapshot
from short_time_262 import CONFIG, HEADER, INPUTS, ORDERS, PREFIX, digest, files
from short_time_262.verify import LAYOUT, replay, validate_audit, verify

PINS = [digest(k) for k in ("checkpoint", "boundary", "chain")]
PUBLIC = dict(
    version="cycle-four-checkpoint-v1", protocol=boundary_snapshot.PROTOCOL,
    reported_gate=True, previous=11514, checkpoint=PINS[0], previous_checkpoint=digest("old"),
    positions=8926258176, step=11650, arm="F2", width=262144, seed=42,
    sidecars={k: digest(k) for k in ("previous", "current", "development", "extra", "profile", "replay")},
)


def sample(label, key, prepared):
    width = CONFIG[key][0]
    repeat = label == "repeat"
    tag = digest([label, key])
    obs = dict(signature=tag, posterior_nll=0.5, accepted=64, active=64 if repeat else 0,
               prefix=width, lexical=PREFIX, prefill_queries=0, decode_queries=4)
    work = dict(aligned_span.work("D", prepared), neural_prefix=width, lexical_prefix=PREFIX)
    setup = dict(table_casts=1, weight_cast_values=LAYOUT["prepared_bf16_values"], other_cast_values=0)
    forward = dict(table_casts=0 if prepared else 64, weight_cast_values=0 if prepared else 5_000_000_000,
                   other_cast_values=100)
    storage = []
    for i in (0, 32, 64):
        n, p = width + i, PREFIX + i
        storage.append(dict(
            neural=n, carry_storage_bytes=516*n + 7*2**20, archived_kv_bytes=512*n,
            page_index_bytes=6*2**20, archived_id_bytes=4*n, continuation_ids=p,
            keys=PREFIX-16 if repeat else p-4, posting_ids=p-4, container_bytes=40_000_000,
        ))
    return dict(
        result=dict(observed=obs, work=work, layout=dict(LAYOUT) if prepared else None),
        trace=tag, timeline=aligned_span.timeline(width, PREFIX),
        commits=[digest([tag, i]) for i in range(2)],
        projections=dict.fromkeys(aligned_span.OPS, 64 if prepared else 2048),
        setup=setup if prepared else None, forward=forward,
        scratch=[work["block_kv_peak_bytes"]] * 2, storage=storage,
    )


def fixture():
    audit = {label: {k: {name: sample(label, k, name == "prepared")
                         for name in ("native", "prepared")} for k in CONFIG} for label in INPUTS}
    expected = validate_audit(audit)
    rows, last = [], [0, 0]
    for j, order in enumerate(ORDERS):
        pair = []
        for k in order:
            pre = [9000, 10, 20, 50, 100][j] if k == "L" else 20
            cpu = [2, pre, 3, 12, 3]
            wall = [2 * part + 1 for part in cpu]
            stamps = [[t + 7 for t in last]]
            for a, b in zip(cpu, wall, strict=True):
                stamps.append([stamps[-1][0] + a, stamps[-1][1] + b])
            last = stamps[-1]
            pair.append(dict(path=k, result=deepcopy(expected[k]), stamps=stamps, cpu=cpu, wall=wall))
        rows.append(pair)
    return dict(
        **HEADER, pins=dict(zip(("checkpoint", "boundary", "chain"), PINS, strict=True),
                            primary=digest("development"), probe_131072=digest("extra")),
        files=files(), decisions=[*(digest(i) for i in range(4)), PINS[2]],
        runtime=dict.fromkeys(("python", "numpy", "torch", "cpu_capability"), "fixture"),
        audit=audit, trials=rows, report=replay(rows, expected),
    )


class Replay(TestCase):
    def setUp(self):
        self.data = fixture()
        self.public = deepcopy(PUBLIC)
        archive = patch("short_time_262.read", return_value=self.public)
        archive.start()
        self.addCleanup(archive.stop)

    def test_warmup_excluded_all_measured_pairs_kept(self):
        report = verify(self.data, *PINS)
        self.assertEqual(report["cpu"]["long_over_short"]["total"]["values"], [.75, 1., 1.75, 3.])
        self.assertEqual(report["wall"]["median_ns"]["S"]["total"], 85)
        self.assertEqual(report["wall"]["median_ns"]["L"]["through_first"], 83)
        self.assertAlmostEqual(report["cpu"]["short_savings_pct"]["total"]["median"], 150/7)
        self.assertLess(report["cpu"]["short_savings_pct"]["total"]["minimum"], 0)

    def test_bad_admission(self):
        for args in (PINS[:2] + [digest("drift")], [PINS[0]] * 3, ["bad", *PINS[1:]]):
            with self.assertRaises(ValueError):
                verify(self.data, *args)
        self.public["sidecars"].pop("extra")
        with self.assertRaises(ValueError):
            verify(self.data, *PINS)

    def test_audit_mutations(self):
        for key, value in (("trace", digest("changed")), ("commits", [digest(1)] * 2),
                           ("storage", []), ("forward", {}), ("scratch", [0, 0])):
            modified = deepcopy(self.data)
            modified["audit"]["clean"]["L"]["prepared"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(modified, *PINS)

    def test_timing_mutations(self):
        for change in (
            lambda d: d["trials"].pop(),
            lambda d: d["trials"][1].reverse(),
            lambda d: d["trials"][1][0]["cpu"].__setitem__(0, True),
            lambda d: d["trials"][0][1]["stamps"][0].__setitem__(0, 1),
            lambda d: d["trials"][4][0]["stamps"][-1].__setitem__(1, 2),
            lambda d: d["trials"][0][0]["result"]["work"].update(queries_per_block=1),
            lambda d: d["report"]["cpu"]["median_ns"]["L"].update(total=1),
            lambda d: d["decisions"].pop(),
            lambda d: d["files"].clear(),
        ):
            modified = deepcopy(self.data)
            change(modified)
            with self.assertRaises(ValueError):
                verify(modified, *PINS)


class StrictFile(TestCase):
    def test_unpinned_duplicate_and_nonfinite_json(self):
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from short_time_262 import HERE, read

        with TemporaryDirectory(dir=HERE) as folder:
            path = Path(folder) / "generated.json"
            value = b'{"test": 1}'
            path.write_bytes(value)
            self.assertEqual(read(path, sha256(value).hexdigest()), {"test": 1})
            with self.assertRaises(ValueError):
                read(path, digest("wrong"))
            for value in (b'{"test":1,"test":2}', b'{"test":1e999}', b'{"test":NaN}'):
                path.write_bytes(value)
                with self.assertRaises(ValueError):
                    read(path, sha256(value).hexdigest())
