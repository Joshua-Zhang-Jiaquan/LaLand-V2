"""Compare cheap prompt codes with the same active F2 projections and lexical laws."""

from dataclasses import dataclass

import numpy as np

from confirmation_training.binding import bind
from sketch_compose import compose
from sketch_index import VOCAB
from sketch_intervention import crop
from sketch_law import predict
import sketch_local as local
from sketch_trial.addresses import N, columns, labels, lookup
from sketch_trial.features import propose, revise
from sketch_trial.projection import Transform, require
from sketch_trial.training import checksum

from .encode import encode, storage

_PROMPT = local.SMALL - N
PATHS = ("GL", "P1", "PS", "B", "PF", "PR", "A")
_compare = bind(local.compare, PATHS=PATHS)
_local_compare = bind(local.compare, PATHS=("LL", *PATHS[1:]))


def direct(words, slots, table, *, stages=3):
    """Independent integer dot sums for a local prompt, with no block prefix scans."""
    require(words.shape == (_PROMPT,) and words.dtype == np.uint32 and
            words.max() < VOCAB and stages in (1, 3), "expected one local prompt")
    x = np.zeros((_PROMPT, 64), np.int64)
    for lag in range(1, 2 if stages == 1 else 17):
        bank = 0 if lag == 1 else 1 if lag <= 4 else 2
        ids = slots[words[:-lag]]
        x[lag:] += table[bank, ids].astype(np.int64) * (12, 4, 1)[bank]
    mask = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64))
    return np.sum((x >= 0) * mask, axis=1, dtype=np.uint64)


def codes_for(words, slots, table):
    """Verify both prompt constructions before attaching any neural queries."""
    require(words.shape == (_PROMPT,), "wrong local prompt")
    codes = {}
    for name, count in (("P1", 1), ("PS", 3)):
        x = encode(words, slots, table, stages=count)
        require(np.array_equal(x, direct(words, slots, table, stages=count)),
                "prompt code mismatch")
        codes[name] = x
    normal = codes["PS"]
    codes["B"] = (normal << 16) | (normal >> 48)
    return codes


@dataclass(frozen=True)
class Panel:
    forecasts: dict
    component: local.Panel
    prompt: dict
    active: np.ndarray
    revised: np.ndarray
    postings: dict
    fingerprint: str
    work: dict

    def observe(self, words, trace):
        """Read targets only for the completed forecasts."""
        columns(words, trace)
        require(str(trace["fingerprint"]) == self.fingerprint, "changed input")
        y, lp = labels(words, trace)
        return {k: f.observe(y, lp) for k, f in self.forecasts.items()}


def prepare(words, active_states, trace, transform, weights, slots, table):
    """Require only the final 256 pre-emission states, never hidden prompt states."""
    require(type(words) is np.ndarray and words.shape == (local.LONG,)
            and words.dtype == np.uint32 and words.max() < VOCAB, "wrong words")
    require(type(active_states) is np.ndarray and active_states.shape == (N, 640)
            and active_states.dtype in (np.float32, np.uint16), "wrong active states")
    require(isinstance(transform, Transform) and set(weights) == set("LSFR"), "wrong reader")
    for v in weights.values():
        checksum(v)
    source = {k: trace[k] for k in local.FIELDS}
    short, r = crop(words, dict(**source, y=None, target=None))
    del r["y"], r["target"]
    prompt = codes_for(short[:_PROMPT], slots, table)
    active, real = transform.apply(active_states)
    key = {k: np.concatenate((p, active)) for k, p in prompt.items()}
    blank = np.broadcast_to(np.uint64(0), words.shape)
    g = local.LEXICAL(words, blank, source, transform.frequency, "L")
    lexical = local.LEXICAL(short, blank[-local.SMALL:], r, transform.frequency, "L")
    gl = predict(g.batch, weights["L"])
    ll = predict(lexical.batch, weights["L"])

    posted = {}

    def make(name, case, mode, second=None):
        def record(*args):
            address = lookup(*args)
            pos = address.positions
            require((pos >= -1).all() and (pos < np.arange(_PROMPT, local.SMALL)[:, None]).all(),
                    "noncausal lookup")
            posted[name] = pos
            return address

        return bind(propose, lookup=record)(short, key[case], r, transform.frequency, mode, second)

    p = {k: make(k, k, "S") for k in ("P1", "PS", "B")}
    base = key["PS"]
    revised = revise(p["PS"], base, real, weights["S"])
    p["PF"] = make("PF", "PS", "F")
    p["PR"] = make("PR", "PS", "R", revised)
    unchanged = make("control", "PS", "R", active)
    local._same_proposal(unchanged, p["PF"])
    require(np.array_equal(posted.pop("control"), posted["PF"]), "same query changed the lookup")
    for name, pos in posted.items():
        require(np.array_equal(pos[:, :32], posted["PS"][:, :32]), "lexical address change")
        if name in ("PF", "PR"):
            require(np.array_equal(pos[:, :64], posted["PS"]), "first search differs")
    p["A"] = p["PF"]
    forecasts = {"GL": gl}
    parts = {"LL": ll}
    for name, proposal in p.items():
        arm = "R" if name in ("PR", "A") else "F" if name == "PF" else "S"
        parts[name] = predict(proposal.batch, weights[arm])
        forecasts[name], _ = compose(gl, ll, parts[name])
    require(tuple(forecasts) == PATHS, "missing candidate")
    for law in (*parts.values(), *forecasts.values()):
        local._check_forecast(law)
    summary = dict(
        revised=int((active != revised).sum()),
        changed_positions=int(np.any(posted["PF"] != posted["PR"], axis=1).sum()),
        changed_bits=int(np.unpackbits((prompt["PS"] ^ prompt["P1"]).view(np.uint8)).sum()),
        shared_bytes=storage(), prompt_codes=_PROMPT, active_codes=N,
        slots={k: int((v >= 0).sum()) for k, v in posted.items()},
        counts={k: local._counts(v) for k, v in forecasts.items()})
    doc = str(source["fingerprint"])
    return Panel(forecasts, local.Panel(parts, {}, doc), prompt, active, revised, posted, doc, summary)


def compare(before, after, through):
    """Check the first and second lookups and every probability through a pivot."""
    require(type(through) is int and 0 <= through < N, "invalid cutoff")
    end = through + 1
    for name in before.prompt:
        require(np.array_equal(before.prompt[name], after.prompt[name]), "changed prompt")
    for name in ("active", "revised"):
        require(np.array_equal(getattr(before, name)[:end], getattr(after, name)[:end]),
                "changed query")
    for name in before.postings:
        require(np.array_equal(before.postings[name][:end], after.postings[name][:end]),
                "changed posting")
    return max(_compare(before, after, through),
               _local_compare(before.component, after.component, through))
