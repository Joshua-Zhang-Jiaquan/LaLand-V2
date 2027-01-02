"""Synthetic CPU call graph. No external trace, checkpoint, framework or files."""

from hashlib import sha256
import sys
from unittest import TestCase

import numpy as np

from crossed_capture import EXPECTED, capture, verify_short

N, V = 256, 248070


def tape():
    x = np.tile(np.array([0, 1, 2, 1], np.int32), 4096)
    x[-4096:] = np.tile(np.array([3, 1, 4, 2], np.int32), 1024)
    x[-N+14:-N+16] = [0, 5]  # old-only, then entirely new
    x[-1] = 7
    return x


def _lp(words):
    return np.log((V-words.astype(float))/(V*(V+1)/2))


def record(x):
    first = np.sort(np.unique(x[:-1], return_index=True)[1]).astype(np.int32)
    words = x[first]
    cuts = np.arange(len(x)-N, len(x))
    known = np.searchsorted(first, cuts).astype(np.int32)
    dictionary = np.where(np.arange(len(words)) < known[:, None], _lp(words), -np.inf)
    unseen = np.array([np.setdiff1d(np.arange(32), words[:k])[0] for k in known], np.int32)
    top = np.tile(np.arange(16, dtype=np.int32), (N, 1))
    lp = _lp(top)
    y = x[-N:].copy()
    tags = np.zeros((N, 24), np.int32)
    distance = np.zeros_like(tags)
    keep = x[cuts-1] == x[0]
    tags[keep, 0] = x[1]
    distance[keep, 0] = cuts[keep]-1
    return dict(first=first, words=words, nknown=known, y=y, dictionary=dictionary.astype(np.float32),
                top_id=top, top_lp=lp, pred=top[:, 0], high=lp[:, 0], next=lp[:, 1],
                target=_lp(y), old_target=_lp(y).astype(np.float32), total=np.ones(N),
                entropy=np.full(N, 12.), fingerprint=sha256(x.astype("<u4")).hexdigest(),
                unseen_id=unseen, unseen_best=_lp(unseen), token=tags, distance=distance,
                length=(distance > 0).astype(np.int16), support=_lp(tags), support_without_labels=True)


def novelty(x, r):
    label = np.array([-int(w in x[:len(x)-N+i]) for i, w in enumerate(r["y"])], np.int32)
    p = np.zeros((N, 400))
    top = np.full(p.shape, -1, np.int32)
    peak = np.full(p.shape, -np.inf, np.float32)
    p[:, 0], top[:, 0], peak[:, 0] = 1., r["unseen_id"], 0.
    return dict(p=p, top=top, peak=peak, moments=np.zeros((N, 400, 4), np.float32), label=label,
                native=r["target"], winner=r["unseen_id"], unseen=r["unseen_best"],
                missing=1.-np.exp(r["dictionary"].astype(float)).sum(1),
                y=r["y"], entropy=r["entropy"], high=r["high"])


class Net:
    copy_head = object()

    def __init__(self):
        self.runs = []

    def rotation(self, y, start):
        return start

    def prepare(self, y, rotation, ck, labels, past):
        self.runs.append((rotation, y.size))
        predecessor = past[0] if past is not None else 0
        return object(), (predecessor, 0, 0, 0, 0, object()), None, None, (int(y.flat[-1]),)

    def denoise(self, y, steps, rotation, plan, bank):
        states = np.r_[bank[0], y.reshape(-1)[:-1]].reshape(y.shape).astype(np.uint16)
        return np.broadcast_to(states[..., None], (*y.shape, 672)), None, None


def decode(net, ids, past, offset):
    y = ids.reshape(1, -1, 32)
    rot = net.rotation(y, offset)
    plan, bank, _, _, state = net.prepare(y, rot, False, False, past)
    h, _, _ = net.denoise(y, np.ones(y.shape[:2], np.int64), rot, plan, bank)
    return h, state


class Trace:
    pivot = 123

    def __init__(self, net, x, check):
        self.net, self.x, self.check = net, x, check
        self.ends = np.arange(3840, 4096, dtype=np.int32)
        self.count = self.scored = 0
        self.state = None
        self.hidden = []

    def commit(self, ids, past):
        h, self.state = decode(self.net, ids, past, self.count)
        self.hidden.append(h[..., 0].ravel())
        self.count += ids.size
        return self.state

    def rotation(self, y, start):
        return self.net.rotation(y, start)

    def prepare(self, *args):
        return self.net.prepare(*args)

    def denoise(self, y, *args):
        out = self.net.denoise(y, *args)
        self.hidden.append(out[0][..., 0].ravel())
        self.count += y.size
        if self.check:
            changed = y.reshape(1, -1).copy()
            changed[:, self.pivot:] = (changed[:, self.pivot:]+19) % V
            alt, _ = decode(self.net, changed, self.state, 3840)
            prefix = self.pivot+1
            if not np.array_equal(alt[..., 0].ravel()[:prefix], self.hidden[-1][:prefix]):
                raise AssertionError("changed prefix")
        return out

    def score_slots(self, h, bank, chosen):
        self.scored += int(chosen.sum())
        return np.broadcast_to(np.float32(0.), (16, V))

    def finalize(self, r):
        np.testing.assert_array_equal(self.ends, np.arange(16128, 16384))
        bits = np.broadcast_to(np.concatenate(self.hidden)[:, None], (4096, 640))
        return bits, novelty(self.x, r)


def vocab(probe, x, size, *, change=""):
    start = len(x)-size
    seq = x.astype(np.int64)[None]
    state = None
    for i in range(0, start, 1024):
        part = seq[:, i:min(i+1024, start)]
        if change == "dropped" and i == 0:
            continue
        if change == "crop" and i == 12288:
            part = part[:, 1:]
        state = probe.commit(part, state)
    y = seq[:, start:].reshape(1, -1, 32)
    rot = probe.rotation(y, start - (change == "start"))
    plan, bank, _, _, _ = probe.prepare(y, rot, False, False, None if change == "past" else state)
    h, _, _ = probe.denoise(y, np.ones(y.shape[:2], np.int64), rot, plan, bank)
    for j in range(0, size, 16):
        if change == "omitted" and j == 240:
            break
        index = np.arange(N).reshape(y.shape)
        chosen = (index >= j) & (index < j+16)
        probe.score_slots(h, tuple(list(bank)) if change == "bank" else bank,
                          ~chosen if change == "mask" else chosen)
    return record(x)


class Crossed(TestCase):
    def test_short_neural_and_long_lexical(self):
        x = tape()
        net = Net()
        r, bits, new, counts = capture(Trace, vocab, net, x)
        self.assertEqual(net.runs, [(0, 1024), (1024, 1024), (2048, 1024), (3072, 768),
                                    (3840, 256), (3840, 256)])
        self.assertEqual(counts, EXPECTED)
        self.assertEqual(counts["blocks"], 136)
        self.assertEqual(counts["skipped_tokens"], 12288)
        short = record(x[-4096:])
        ref = np.broadcast_to(np.r_[0, x[-4096:-1]].astype(np.uint16)[:, None], bits.shape)
        self.assertTrue(verify_short(x, r, bits, new, short, ref))
        self.assertNotEqual(r["unseen_id"][0], short["unseen_id"][0])
        self.assertEqual(r["unseen_id"][15], short["unseen_id"][15])
        self.assertEqual(new["label"][14], -1)
        self.assertEqual(new["label"][15], 0)
        np.testing.assert_array_equal(x, tape())
        self.assertNotIn("torch", sys.modules)

    def test_older_ids_do_not_reach_decoder(self):
        x = tape()
        r, bits, novel, _ = capture(Trace, vocab, Net(), x)
        x[:12288] = 7
        other, amended, revised, _ = capture(Trace, vocab, Net(), x)
        np.testing.assert_array_equal(bits, amended)
        np.testing.assert_array_equal(r["target"], other["target"])
        self.assertNotEqual(novel["label"][14], revised["label"][14])
        self.assertTrue(verify_short(x, other, amended, revised, record(x[-4096:]), bits))

    def test_bad_inputs_and_call_order(self):
        x = tape()
        for bad in (x[1:], x[None], x.astype(np.int64), np.full_like(x, V), np.full_like(x, -1)):
            with self.assertRaises(ValueError):
                capture(Trace, vocab, Net(), bad)
        for k in ("dropped", "crop", "start", "past", "bank", "mask", "omitted"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                capture(Trace, lambda *a: vocab(*a, change=k), Net(), x)
        with self.assertRaises(ValueError):
            capture(type("Early", (Trace,), dict(pivot=122)), vocab, Net(), x)
        missing = Net()
        missing.copy_head = None
        with self.assertRaises(ValueError):
            capture(Trace, vocab, missing, x)

    def test_shared_and_future_columns_and_identity(self):
        x = tape()
        r, bits, novel, _ = capture(Trace, vocab, Net(), x)
        short = record(x[-4096:])
        for field, index, value in (("dictionary", (0, -1), -10.), ("dictionary", (0, 1), -40.),
                                    ("first", 0, 1), ("nknown", 14, 1), ("entropy", 0, 9.),
                                    ("unseen_id", 1, 0), ("total", 2, .95), ("y", 0, 29)):
            altered = r[field].copy()
            altered[index] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_short(x, dict(r, **{field: altered}), bits, novel, short, bits)
        with self.assertRaisesRegex(ValueError, "dtype"):
            verify_short(x, dict(r, unseen_id=r["unseen_id"].astype(np.int64)), bits, novel, short, bits)
        shifted = r["support"].copy()
        shifted[15, 0] = np.nextafter(shifted[15, 0], 0.)
        with self.assertRaisesRegex(ValueError, "shared native scores"):
            verify_short(x, dict(r, support=shifted), bits, novel, short, bits)
        for field in ("missing", "label", "winner"):
            altered = novel[field].copy()
            altered[0] += 1
            with self.assertRaises(ValueError):
                verify_short(x, r, bits, dict(novel, **{field: altered}), short, bits)
        with self.assertRaises(ValueError):
            verify_short(x, r, bits, novel, short, bits[::-1])
