"""All histories are generated. Keep C++ compilation and tensor work single-threaded."""

from collections import Counter
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import sketch_clock as clock
from sketch_clock import rows
from sketch_clock import LENGTH, N, PROMPT, measure, verify
from sketch_clock.audit import _check_times
from sketch_clock.rows import Native, TraceMap
from sketch_clock.tests.generated import fixture, trace
from sketch_index import Index, VOCAB
from sketch_trial.projection import Transform


class Generated(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words, cls.states, cls.trace, cls.transform, cls.weights, cls.lp = fixture()
        cls.args = cls.words, cls.states, cls.trace, cls.transform, cls.weights
        cls.runs, cls.meters = {}, {}
        for mode in "LSFR":
            calls = Counter()
            writes = []

            class Observed(Index):
                def __init__(self, capacity):
                    calls["open"] += 1
                    super().__init__(capacity)

                def extend(self, ids, codes):
                    calls["prefix"] += len(ids)
                    super().extend(ids, codes)

                def lexical(self):
                    calls["lexical"] += 1
                    return super().lexical()

                def first(self, key):
                    calls["first"] += 1
                    return super().first(key)

                def second(self, key):
                    calls["second"] += 1
                    return super().second(key)

                def evidence(self, pos, key):
                    calls["slots"] += len(pos)
                    return super().evidence(pos, key)

                def stats(self, ids):
                    calls["stats_words"] += len(ids)
                    return super().stats(ids)

                def append(self, word, code):
                    writes.append((self.position, word, code))
                    super().append(word, code)

            original = rows.predict

            def predict(batch, theta):
                key = next(k for k, v in cls.weights.items() if v is theta)
                calls["rank_"+key] += 1
                return original(batch, theta)

            with patch.object(clock, "Index", Observed), patch.object(rows, "predict", predict):
                run = measure(*cls.args, mode)
            cls.runs[mode] = run
            cls.meters[mode] = calls, writes

    def test_every_prediction_and_first_pass_against_immutable_batch(self):
        for mode, run in self.runs.items():
            with self.subTest(mode=mode):
                errors = verify(run, *self.args)
                self.assertEqual(errors["targets"], 256)
                self.assertLessEqual(errors["max_abs_law"], 1.e-12)
                self.assertLessEqual(errors["max_abs_nll"], 1.e-12)
                self.assertEqual(run.index_bytes, 7_424_072)
                self.assertEqual(run.resolver_bytes, VOCAB*4)
                self.assertTrue((run.final["size"] <= clock.CAP[mode]).all())
                self.assertTrue((run.final["unique"] <= run.final["postings"]).all())
                self.assertTrue((run.final["postings"] <= clock.CAP[mode]-15).all())
                self.assertFalse((run.offered & run.reserved).any())
                self.assertTrue(run.repeated.any() and not run.repeated[-1])
                self.assertTrue(np.allclose(run.final["listed"].sum(1)+run.final["residual"],
                                            1., rtol=0, atol=1.e-12))
                if mode in ("F", "R"):
                    for k, v in self.runs["S"].final.items():
                        np.testing.assert_array_equal(v, run.first[k])
        self.assertTrue(np.array_equal(self.runs["F"].second, self.runs["F"].codes))
        self.assertTrue(np.any(self.runs["R"].second != self.runs["R"].codes))

    def test_exact_slot_bounds_and_single_commit(self):
        for mode, run in self.runs.items():
            calls, writes = self.meters[mode]
            self.assertEqual(calls["open"], 1)
            self.assertEqual(calls["prefix"], PROMPT)
            self.assertEqual(calls["lexical"], N*(mode == "L"))
            self.assertEqual(calls["first"], N*(mode != "L"))
            self.assertEqual(calls["second"], N*(mode in ("F", "R")))
            self.assertEqual(calls["slots"], N*(clock.CAP[mode]-15))
            self.assertEqual(calls["stats_words"], N*clock.CAP[mode])
            for key in "LSFR":
                self.assertEqual(calls["rank_"+key], N*(key == mode or
                                                        (key == "S" and mode in ("F", "R"))))
            self.assertEqual(writes, list(zip(range(PROMPT, LENGTH), self.words[-N:],
                                               self.runs["S"].codes, strict=True)))
            self.assertEqual(run.calls["first_prediction"], N)
            self.assertEqual(run.calls["second_prediction"], N*(mode in ("F", "R")))
            self.assertEqual(run.calls["feedback"], N*(mode == "R"))

    def test_labels_only_after_prediction_and_suffix_mutation(self):
        at = 91
        changed = self.words.copy()
        changed[PROMPT+at:] = (changed[PROMPT+at:]+1) % 96
        other = self.states.copy()
        other[PROMPT+at+1:] ^= 0x8000
        alternate = trace(changed, self.lp)
        count = [0]
        original = clock.forecast

        def meter(*args):
            result = original(*args)
            count[0] += 1
            return result

        class Guarded(np.ndarray):
            def __getitem__(self, key):
                if self.shape == (LENGTH,):
                    if isinstance(key, slice):
                        if key.stop is None or key.stop > PROMPT:
                            raise ValueError("premature word slice")
                    elif key != PROMPT+count[0]-1:
                        raise ValueError("premature accepted word")
                elif self.shape == (N,) and key != slice(count[0]-1, count[0]):
                    raise ValueError("premature target field")
                return super().__getitem__(key)

        for key in ("target", "y"):
            alternate[key] = alternate[key].view(Guarded)
        with patch.object(clock, "forecast", meter):
            x = measure(changed.view(Guarded), other, alternate,
                        self.transform, self.weights, "R")
        self.assertEqual(count[0], N)
        y = self.runs["R"]
        np.testing.assert_array_equal(x.nll[:at], y.nll[:at])
        np.testing.assert_array_equal(x.second[:at+1], y.second[:at+1])
        for pair in ((x.first, y.first), (x.final, y.final)):
            for key, arr in pair[0].items():
                if isinstance(arr, np.ndarray):
                    np.testing.assert_array_equal(arr[:at+1], pair[1][key][:at+1])

    def test_equal_query_equal_parameters(self):
        # Each raw coordinate has magnitude 1. Total feedback magnitude is at most .75.
        basis = np.zeros(640, np.float32)
        basis[0] = 1.
        states = np.broadcast_to(basis, (LENGTH, 640))
        transform = Transform(np.zeros(64), np.ones(64), self.transform.frequency)
        common = dict(self.weights, R=self.weights["F"])
        left, right = (measure(self.words, states, self.trace, transform, common, mode)
                       for mode in ("F", "R"))
        np.testing.assert_array_equal(left.codes, right.second)
        for key, a in left.final.items():
            np.testing.assert_array_equal(a, right.final[key])
        np.testing.assert_array_equal(left.nll, right.nll)
        np.testing.assert_array_equal(left.hit, right.hit)

    def test_no_supported_word_and_tied_native_order(self):
        resolver = TraceMap(self.trace, self.words[:PROMPT])
        for i in (0, 1):
            native = resolver.row(self.trace, i)
            self.assertEqual(native.top[0, 0], self.trace["pred"][i])
        native = Native(np.arange(16, dtype=np.uint32)[None],
                        np.full((1, 16), -np.log(128.)), np.array([np.log(128.)]),
                        np.arange(128, dtype=np.int32), np.full(128, -np.log(128.), np.float32))
        with Index(128) as idx:
            idx.extend(np.arange(80, dtype=np.uint32), np.zeros(80, np.uint64))
            code, key, s, result = clock.forecast(idx, np.zeros((1, 640), np.float32),
                                                  native, self.transform, self.weights,
                                                  "R", lambda k: None)
            self.assertEqual(code, key)
            self.assertEqual(idx.position, 80)
            self.assertEqual(s[0].supported[0], 0)
            self.assertEqual(result[0].supported[0], 0)

    def test_failure_and_clock_accounting(self):
        r = self.runs["L"]
        with self.assertRaises(ValueError):
            _check_times(replace(r, calls=dict(r.calls, second_prediction=N)))
        wrong = dict(r.final, candidate_sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "different features"):
            verify(replace(r, final=wrong), *self.args)
        resolver = TraceMap(self.trace, self.words[:PROMPT])
        with self.assertRaises(ValueError):
            resolver.row(dict(self.trace, nknown=np.zeros(N, np.int32)), 0)
        with self.assertRaises(ValueError):
            measure(*self.args, "invalid")
        with self.assertRaises(ValueError):
            measure(*self.args[:-1], dict(self.weights, R=np.zeros(39)), "R")

    def test_coarse_clock_is_flagged(self):
        with (patch.object(clock, "process_time_ns", side_effect=[10, 10, 30]),
              patch.object(clock, "thread_time_ns", side_effect=[20, 25, 40]),
              patch.object(clock, "perf_counter_ns", side_effect=[100, 115, 140])):
            timer = clock._Timer()
            timer.mark("init")
            timer.mark("prefill")
        self.assertEqual(timer.zero_ticks["cpu"]["init"], 1)
        self.assertEqual(timer.zero_ticks["thread"]["init"], 0)
        self.assertEqual(timer.clocks["cpu"]["init"], 0)
        self.assertEqual(sum(timer.clocks["cpu"].values()), 20)
