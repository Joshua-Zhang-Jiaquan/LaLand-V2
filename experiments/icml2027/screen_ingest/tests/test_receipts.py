"""Generated log and board samples for the four-way reader screen."""

import json
from datetime import datetime, timezone
from io import BytesIO
from unittest import TestCase

from screen_ingest import LABELS, MANIFEST, PARENT, TOKENS, _read, telemetry


def start(step=0, retry=0):
    return dict(kind="start", step=step, who="plain", parent=PARENT, release=MANIFEST,
                read_params=46338, total=200739621, tokens=TOKENS, batch=24,
                gpu="H100", retry=retry)


def dev(step):
    row = [3.48, 3.3, 3.1, .1, .5, .25, .25, .5]
    return dict(kind="development", step=step, documents=[row] * 64,
                labels=list(LABELS), metrics=dict(zip(LABELS, row)), nll_gap=.001, norm_gap=0.)


def history():
    rows = [start(), dev(0), dict(kind="initial", step=0, nll=3.1)]
    for j in range(1, 257):
        rows.append(dict(kind="update", step=j, start=float(j), seconds=1., tps=TOKENS,
                         grad=1., losses=[1., 1., 1., 1.], mean_gpu_busy=.95,
                         mean_board_fraction=.92, peak_board_fraction=.93))
        if j in (16, 64, 256):
            rows += [dev(j), dict(kind="decision", step=j, seed=42, release=MANIFEST,
                                  parent=PARENT, reader="plain", best_step=j, best=3.1)]
    return rows


def read(rows):
    stream = BytesIO(b"".join((json.dumps(x) + "\n").encode() for x in rows) + b'{"kind"')
    return _read(stream, "plain", 256)


class Verification(TestCase):
    def test_paired_panel_and_partial_tail(self):
        steps, docs = read(history())
        self.assertEqual(len(steps), 256)
        self.assertEqual(set(docs), {0, 16, 64, 256})

    def test_resume_discards_stale_measurements(self):
        rows = history()
        split = next(j for j, x in enumerate(rows) if x["kind"] == "update" and x["step"] == 65)
        a = read(rows + [start(64, 1)] + rows[split:])
        self.assertEqual(len(a[0]), 256)
        with self.assertRaises(ValueError):
            read(rows + [start(64, 1)])

    def test_changed_identity_and_invalid_law(self):
        for index, patch in [(0, {"who": "credit"}), (0, {"read_params": 3}), (0, {"retry": -1}),
                             (1, {"labels": list(reversed(LABELS))}), (1, {"norm_gap": .002}),
                             (1, {"documents": dev(0)["documents"][:-1]}), (-1, {"seed": 51}),
                             (-1, {"best": 4}), (-2, {"metrics": {}}), (3, {"grad": float("nan")}),
                             (4, {"tps": 1}), (4, {"step": 3})]:
            rows = history()
            rows[index].update(patch)
            with self.subTest(index=index, patch=tuple(patch)), self.assertRaises(ValueError):
                read(rows)

    def test_clock_scope_and_missing_samples(self):
        origin = datetime(2027, 1, 2, tzinfo=timezone.utc).timestamp()
        def sample(n):
            stream = BytesIO()
            for t in (0, 5, 10, 15):
                for rank in range(n):
                    used = 75000 if rank else 74000
                    stream.write(f"2027/01/02 00:00:{t:02d}.000,{rank},99,{used},81000,0\n".encode())
            stream.seek(0)
            return stream
        report = telemetry(sample(8), origin + 1, origin + 14)
        self.assertEqual(report["samples"], 16)
        self.assertTrue(report["complete"])
        self.assertEqual(report["min_busy_percent"], 99.)
        self.assertLess(report["min_occupancy_percent"], report["occupancy_percent"])
        self.assertFalse(telemetry(sample(7), origin, origin+15)["complete"])
        self.assertFalse(telemetry(sample(8), origin, origin+30)["complete"])
