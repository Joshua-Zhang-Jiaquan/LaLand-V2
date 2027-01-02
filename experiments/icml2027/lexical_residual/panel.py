"""Fixed-support reranking and independent checks for pre-emission features."""
from dataclasses import dataclass
from math import log2

import numpy as np

from confirmation_training.binding import bind
from prompt_codes.panel import codes_for
from sketch_index import Index
from sketch_law import predict
import sketch_local as local
from sketch_trial.addresses import labels
from sketch_trial.features import FEATURES, propose
from sketch_trial.projection import Transform, require
from sketch_trial.training import checksum

from . import ARMS, features, scoring

PATHS = ("GL", "C", "B", "A", "F")
_compare = bind(local.compare, PATHS=PATHS)
_D = {k: FEATURES.index(k) for k in ("surprise", "recency", "suffix")}


def _oracle(words, prompt, active, proposed, z, counts):
    """Independent wider index and scalar word matching, including negative agreements."""
    b = proposed.batch
    require(counts.dtype == np.int32 and counts.shape == b.words.shape
            and set(z) == set(ARMS) and all(a.dtype == np.float64 and a.flags.c_contiguous
            and a.shape == (len(counts), 6) for a in z.values()), "wrong feature layout")
    expected = {k: np.zeros_like(v) for k, v in z.items()}
    sizes = np.zeros_like(counts)
    with Index(16384) as store:
        store.extend(words[:16128], np.zeros(16128, np.uint64))
        for row in range(256):
            vocab = {int(b.words[j]): j for j in range(b.ptr[row], b.ptr[row + 1])}
            where = {}
            for pos in set(store.lexical().ravel().tolist()):
                require(-1 <= pos < row + 16128, "noncausal posting")
                if 12288 <= pos < 16128:
                    word = int(words[pos])
                    if word != proposed.reserved[row]:
                        j = vocab[word]
                        where.setdefault(j, []).append(int(prompt[pos - 12288]))
            for j, values in where.items():
                n = len(values)
                sizes[j] = n
                u, r, s = (float(b.X[j, _D[k]]) for k in ("surprise", "recency", "suffix"))
                expected["control"][j] = (1., log2(1 + n) / 6., u, s, r, u * s)
                for name in ("aligned", "rotated"):
                    codes = values if name == "aligned" else [
                        ((v & ((1 << 48) - 1)) << 16) | (v >> 48) for v in values]
                    agree = [1. - (v ^ int(active[row])).bit_count() / 32. for v in codes]
                    best = max(agree)
                    expected[name][j] = (1., sum(agree) / n, best, best * u, best * s, best * r)
            store.append(int(words[row + 16128]), 0)
    require(np.array_equal(counts, sizes), "wrong distinct eligible counts")
    drift = max(float(np.abs(expected[k] - z[k]).max()) for k in ARMS)
    require(np.isfinite(drift) and drift <= 1.e-12, "unreconciled features")
    return drift


@dataclass(frozen=True)
class Inputs:
    proposal: object
    offset: np.ndarray
    z: dict
    counts: np.ndarray
    baseline: object
    fingerprint: str
    maximum: float
    prompt: np.ndarray
    active: np.ndarray

    def forecast(self, fitted):
        require(set(fitted) == set(ARMS), "need three fits")
        out = {"GL": self.baseline}
        for k, name in (("C", "control"), ("B", "rotated"), ("A", "aligned"), ("F", "rotated")):
            beta = fitted["aligned" if k == "F" else name]
            law = scoring.predict(self.proposal.batch, self.offset, self.z[name], beta)
            local._check_forecast(law)
            require(np.array_equal(law.delta[self.counts == 0], self.baseline.delta[self.counts == 0]),
                    "changed an unexposed logit")
            out[k] = law
        return Panel(self, out)


@dataclass(frozen=True)
class Panel:
    inputs: Inputs
    forecasts: dict

    def observe(self, words, trace):
        require(str(trace["fingerprint"]) == self.inputs.fingerprint, "changed labels")
        y, lp = labels(words, trace)
        return {k: v.observe(y, lp) for k, v in self.forecasts.items()}


def prepare(words, states, trace, transform, slots, table, theta):
    """Use only prompt IDs and 256 active states. Labels are not passed to the proposal."""
    require(isinstance(transform, Transform) and isinstance(words, np.ndarray)
            and words.shape == (16384,) and words.dtype == np.uint32
            and isinstance(states, np.ndarray) and states.shape == (256, 640), "wrong inputs")
    checksum(theta)
    slim = {k: trace[k] for k in local.FIELDS}
    prompt = codes_for(words[12288:16128], slots, table)["PS"]
    active = transform.apply(states)[0]
    proposal, z, counts = features.extract(words, slim, transform.frequency, prompt, active)
    original = propose(words, np.zeros(16384, np.uint64), slim, transform.frequency, "L")
    local._same_proposal(proposal, original)
    maximum = _oracle(words, prompt, active, proposal, z, counts)
    offset = scoring.linear(proposal.batch, theta)
    base = predict(proposal.batch, theta)
    zero = scoring.predict(proposal.batch, offset, z["aligned"], np.zeros(6))
    for field in ("delta", "logz", "listed", "residual", "scale", "pred", "adjustment"):
        a, b = getattr(base, field), getattr(zero, field)
        require(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(),
                "zero residual changed lexical law")
    return Inputs(proposal, offset, z, counts, base, str(slim["fingerprint"]), maximum,
                  prompt, active)


def compare(p, alt, through):
    """Check identical forecasts up to the modified target, inclusive."""
    worst = _compare(p, alt, through)
    j = through + 1
    a, b = p.inputs, alt.inputs
    end = int(a.proposal.batch.ptr[j])
    require(np.array_equal(a.active[:j], b.active[:j]) and np.array_equal(a.prompt, b.prompt)
            and np.array_equal(a.counts[:end], b.counts[:end]), "query or visibility changed")
    for k in ARMS:
        require(np.array_equal(a.z[k][:end], b.z[k][:end]), "prefix features changed")
    return worst
