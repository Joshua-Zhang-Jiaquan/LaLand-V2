"""Capture a short native decoder against a long, independently committed lexical tape."""

import numpy as np

from .checks import LONG, SHORT, TAIL, V, check, sequence, verify_short

__all__ = ["capture", "verify_short", "EXPECTED"]

EXPECTED = dict(outer_commits=16, skipped_commits=12, skipped_tokens=12288,
                neural_commits=4, prompt_tokens=3840, suffix_tokens=256,
                mutation_probes=1, mutation_tokens=256, rotations=6, prepares=6,
                denoises=6, blocks=136, score_batches=16, scored_tokens=256)
_PARTS = (1024, 1024, 1024, 768, TAIL, TAIL)
_STARTS = (0, 1024, 2048, 3072, 3840, 3840)
_DROP = LONG - SHORT


def _array(x):
    # Only CPU integer and Boolean inputs are inspected. Hidden states, banks
    # and logits pass through in their original framework and precision.
    return x if isinstance(x, np.ndarray) else x.numpy()


def _tokens(x, expected, shape):
    a = _array(x)
    check(a.dtype == np.int64 and a.shape == shape
          and np.array_equal(a.reshape(-1), expected), "different token sequence or layout")


class _Neural:
    """Observe the actual decoder entry points, including the internal mutation probe."""

    def __init__(self, net, local, counts):
        self.net, self.local, self.counts = net, local, counts
        self.past = self.phase = self.scoring = None

    def __getattr__(self, name):
        return getattr(self.net, name)

    def rotation(self, y, start):
        i = self.counts["rotations"]
        check(i < len(_PARTS) and self.phase is None and start == _STARTS[i],
              "incorrect local rotary position")
        size = _PARTS[i]
        want = self.local[start:start+size]
        if i == 5:
            want = want.copy()
            want[123:] = (want[123:]+19) % V
            self.counts["mutation_probes"] += 1
            self.counts["mutation_tokens"] += size
        elif i == 4:
            self.counts["suffix_tokens"] += size
        _tokens(y, want, (1, size//32, 32))
        rotation = self.net.rotation(y, start)
        self.phase = (y, rotation)
        self.counts["rotations"] += 1
        return rotation

    def prepare(self, y, rotation, ck, labels, past):
        check(self.phase is not None and len(self.phase) == 2 and y is self.phase[0]
              and rotation is self.phase[1] and ck is False and labels is False
              and past is self.past, "wrong preparation or state")
        result = self.net.prepare(y, rotation, ck, labels, past)
        plan, bank, _, _, state = result
        if self.counts["prepares"] < 4:
            check(state is not None, "missing short prefix carry")
            self.past = state
        self.phase = (y, rotation, plan, bank)
        self.counts["prepares"] += 1
        self.counts["blocks"] += int(y.shape[1])
        return result

    def denoise(self, y, steps, rotation, plan, bank):
        check(self.phase is not None and len(self.phase) == 4
              and all(a is b for a, b in zip((y, rotation, plan, bank), self.phase, strict=True))
              and steps.shape == y.shape[:2] and (_array(steps) == 1).all(),
              "incorrect denoising inputs")
        result = self.net.denoise(y, steps, rotation, plan, bank)
        h = result[0]
        check(h.shape[:-1] == y.shape and h.shape[-1] >= 640, "incorrect decoder shape")
        if self.counts["denoises"] == 4:
            check(self.net.copy_head is not None and len(bank) == 6, "missing short pointer")
            self.scoring = (h, bank)
        self.phase = None
        self.counts["denoises"] += 1
        return result


def capture(base, vc_capture, net, x):
    """Return long lexical fields, short BF16 bits, long novelty and observed counts.

    Inject the checked 4096-position Trace class, vocabulary capture function,
    and a frozen CPU decoder or projection-counting view. The caller owns all
    model contexts and authentication. Only the short prefix reaches the net.
    """
    x = sequence(x).copy()
    counts = dict.fromkeys(EXPECTED, 0)
    neural = _Neural(net, x[_DROP:], counts)

    class Cross(base):
        def __init__(self, network, tape):
            super().__init__(network, tape, True)
            check(self.check is True and self.count == self.scored == 0 and self.state is None
                  and np.array_equal(self.ends, np.arange(SHORT-TAIL, SHORT)),
                  "need a fresh checked short trace")
            self.ends = np.arange(LONG-TAIL, LONG, dtype=np.int32)
            self.cursor = 0

        def commit(self, ids, past):
            t = self.cursor
            n = min(1024, LONG-TAIL-t)
            check(n > 0 and past is self.state and self.count == max(0, t-_DROP),
                  "misaligned commit")
            _tokens(ids, self.x[t:t+n], (1, n))
            self.cursor += n
            counts["outer_commits"] += 1
            if t < _DROP:
                check(past is None and n == 1024, "leaked carry from suppressed prefix")
                counts["skipped_commits"] += 1
                counts["skipped_tokens"] += n
                return None
            state = super().commit(ids, past)
            check(state is self.state is self.net.past and self.count == self.cursor-_DROP,
                  "uncommitted local state")
            counts["neural_commits"] += 1
            counts["prompt_tokens"] += n
            return state

        def rotation(self, y, start):
            check(start == self.cursor == LONG-TAIL and self.count == SHORT-TAIL,
                  "incorrect outer suffix start")
            return super().rotation(y, start-_DROP)

        def score_slots(self, h, bank, chosen):
            j = counts["scored_tokens"]
            mask = _array(chosen)
            check(self.net.scoring is not None and self.net.scoring[0] is h
                  and self.net.scoring[1] is bank and counts["denoises"] == 6
                  and j == self.scored < TAIL and mask.shape == (1, 8, 32)
                  and mask.dtype == np.bool_
                  and np.array_equal(np.flatnonzero(mask), np.arange(j, j+16)),
                  "incorrect score batch or alternate pointer")
            scores = super().score_slots(h, bank, chosen)
            check(scores.shape == (16, V) and self.scored == j+16, "missing scores")
            counts["score_batches"] += 1
            counts["scored_tokens"] += 16
            return scores

    probe = Cross(neural, x)
    r = vc_capture(probe, x, TAIL)
    check(counts == EXPECTED and neural.phase is None and probe.count == SHORT,
          "incomplete crossed capture")
    bits, novel = probe.finalize(r)
    check(bits.shape == (SHORT, 640) and bits.dtype == np.uint16, "wrong hidden payload")
    return r, bits, novel, counts
