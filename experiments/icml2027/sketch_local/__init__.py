"""Apply lexical evidence from a longer history to an independently cropped neural reader."""

from dataclasses import dataclass
import numpy as np

from confirmation_training.binding import bind
from sketch_compose import compose
from sketch_index import VOCAB, storage
from sketch_intervention import crop
from sketch_law import predict
import sketch_lexical
from sketch_trial.addresses import N, columns, labels, lookup
from sketch_trial.features import propose
from sketch_trial.projection import require
from sketch_trial.training import _proposals, checksum


__all__ = ["PATHS", "Panel", "build", "compare", "pool"]
SMALL, LONG = 4096, 16384
LOCAL = ("LL", "LS", "LF", "LR")
PATHS = (*LOCAL, "GL", "GS", "GF", "GR")
FIELDS = ("fingerprint", "words", "first", "nknown", "dictionary",
          "entropy", "high", "pred", "top_id", "top_lp")
INTEGER = ("ptr", "words", "_top", "_other")
REAL = ("logp", "_high", "_other_lp")
LEXICAL = bind(propose, lookup=bind(lookup, Index=sketch_lexical.Index))


def _same_proposal(a, b):
    for field in ("postings", "representative", "supported", "reserved", "unique"):
        require(np.array_equal(getattr(a, field), getattr(b, field)), "lexical evidence changed")
    for field in INTEGER + REAL + ("X",):
        require(np.array_equal(getattr(a.batch, field), getattr(b.batch, field)),
                "lexical candidate or feature changed")


def _counts(law):
    rows = np.diff(law._batch.ptr)
    return dict(entries=int(rows.sum()), max_width=int(rows.max()),
                repairs=int(np.count_nonzero(law.adjustment)),
                max_repair=float(law.adjustment.max()))


def _check_forecast(law):
    b = law._batch
    require(b.n == N and 15 <= np.diff(b.ptr).min() and np.diff(b.ptr).max() <= 143,
            "invalid candidate width")
    total = np.add.reduceat(law.listed, b.ptr[:-1]) + law.residual
    require(np.isfinite(law.delta).all() and np.abs(law.delta).max() <= 12.
            and np.isfinite(law.logz).all() and (law.listed >= 0).all()
            and (law.residual >= 0).all() and np.all(np.abs(total - 1.) <= 1.e-12),
            "malformed probabilities")


@dataclass(frozen=True)
class Panel:
    """Eight predictive distributions formed before any target is scored."""
    forecasts: dict
    work: dict
    fingerprint: str

    def observe(self, words, trace):
        require(self.fingerprint == str(trace["fingerprint"]), "different input")
        columns(words, trace)
        y, target = labels(words, trace)
        loss, hit, clipped = {}, {}, {}
        for name in PATHS:
            s = self.forecasts[name].observe(y, target)
            require(s.nll.shape == s.hit.shape == (N,) and np.isfinite(s.nll).all()
                    and (s.nll >= 0.).all() and s.hit.dtype == np.bool_, "invalid scores")
            loss[name], hit[name] = s.nll, s.hit
            clipped[name] = int(s.clipped.sum())
        return loss, hit, dict(**self.work, clipped_loss=clipped)


def build(words, states, trace, transform, weights, *, verify=True):
    """The 4K states and entire vocabulary law must come from the same short neural pass.

    The 16K word list supplies the longer lexical history. During a lookup the
    index has received only words strictly before the query. The independent
    replay changes both the current word and all later words to test causality.
    """
    require(isinstance(words, np.ndarray) and words.shape == (LONG,) and
            words.dtype == np.uint32 and words.max() < VOCAB, "wrong lexical history")
    require(isinstance(states, np.ndarray) and states.shape == (SMALL, 640) and
            states.dtype in (np.uint16, np.float32), "expected only the 4K neural states")
    require(set(weights) == set("LSFR") and type(verify) is bool, "need all four fixed heads")
    for v in weights.values():
        checksum(v)
    # Exclude outcome fields, even when a trace happens to contain them.
    base = {k: trace[k] for k in FIELDS}
    short, r = crop(words, dict(**base, y=None, target=None))
    del r["y"], r["target"]
    p, changed = _proposals(short, states, r, transform, tuple("LSFR"), weights["S"], verify)
    local_bytes = storage(SMALL)
    require(all(a.capacity_bytes == local_bytes for a in p.values()), "wrong local allocation")
    # The L-only adapter accepts an explicit all-zero placeholder and stores no codes.
    # A read-only broadcast uses a single scalar irrespective of history length.
    empty = np.broadcast_to(np.uint64(0), (LONG,))
    g = LEXICAL(words, empty, base, transform.frequency, "L")
    require(g.capacity_bytes == sketch_lexical.storage(LONG), "wrong lexical allocation")
    if verify:
        _same_proposal(g, propose(words, empty, base, transform.frequency, "L"))
    paths = {"L" + a: predict(p[a].batch, weights[a]) for a in "LSFR"}
    paths["GL"] = predict(g.batch, weights["L"])
    details = {}
    for a in "SFR":
        key = "G" + a
        paths[key], details[key] = compose(paths["GL"], paths["LL"], paths["L" + a])
    for law in paths.values():
        _check_forecast(law)
    require(tuple(paths) == PATHS, "missing reader")
    work = dict(targets=N, local_bytes=local_bytes, global_bytes=g.capacity_bytes,
                projections=SMALL, changed_codes=int(changed),
                global_slots=int(g.postings.sum()), local_slots=int(p["R"].postings.sum()),
                paths={k: _counts(v) for k, v in paths.items()}, composition=details)
    return Panel(paths, work, str(base["fingerprint"]))


def compare(before, after, through, *, local_only=False):
    """Compare all listed and remaining probabilities through a zero-based target index."""
    require(type(through) is int and 0 <= through < N and type(local_only) is bool,
            "invalid comparison cutoff")
    end = through + 1
    worst = 0.
    for name in LOCAL if local_only else PATHS:
        x, y = before.forecasts[name], after.forecasts[name]
        a, b = x._batch, y._batch
        require(np.array_equal(a.ptr[:end+1], b.ptr[:end+1]), "prefix row boundaries changed")
        m = int(a.ptr[end])
        for field in ("words", "logp", "X"):
            require(np.array_equal(getattr(a, field)[:m], getattr(b, field)[:m]),
                    "prefix candidates changed")
        for field in ("_top", "_high", "_other", "_other_lp"):
            require(np.array_equal(getattr(a, field)[:end], getattr(b, field)[:end]),
                    "unchanged ranking control failed")
        require(np.array_equal(x.pred[:end], y.pred[:end]), "greedy prefix changed")
        for field, n in (("listed", m), ("delta", m), ("residual", end), ("logz", end),
                         ("adjustment", end), ("scale", end)):
            v = float(np.max(np.abs(getattr(x, field)[:n]-getattr(y, field)[:n]), initial=0.))
            require(np.isfinite(v) and v <= 1.e-11, "prefix differs")
            worst = max(worst, v)
    return worst


def pool(records):
    """Aggregate the offline panel counters without retaining document entries."""
    rows = tuple(records)
    require(len(rows) == 64, "incomplete comparison")
    for r in rows:
        require(r["targets"] == N and r["local_bytes"] == storage(SMALL)
                and r["global_bytes"] == sketch_lexical.storage(LONG)
                and r["projections"] == SMALL and 0 <= r["changed_codes"] <= N
                and 0 <= r["global_slots"] <= 32*N and 0 <= r["local_slots"] <= 96*N,
                "inconsistent work counts")
        require(set(r["paths"]) == set(r["clipped_loss"]) == set(PATHS)
                and set(r["composition"]) == {"GS", "GF", "GR"}, "wrong path order")
        for k, detail in r["composition"].items():
            a = r["paths"][k]
            require(detail["rows"] == N and detail["listed"] == a["entries"]
                    and detail["max_listed"] == a["max_width"]
                    and detail["adjusted_rows"] == a["repairs"]
                    and detail["max_adjustment"] == a["max_repair"]
                    and 0 <= detail["clipped_rows"] <= min(detail["clipped_entries"], N)
                    and detail["clipped_entries"] <= a["entries"], "composition checks failed")
        for k, d in r["paths"].items():
            limit = dict(LL=47, GL=47, LS=79, LF=111, LR=111, GS=111, GF=143, GR=143)[k]
            require(15 <= d["max_width"] <= limit and 15*N <= d["entries"] <= d["max_width"]*N
                    and 0 <= d["repairs"] <= N and 0 <= d["max_repair"] <= 2.**-19
                    and 0 <= r["clipped_loss"][k] <= N, "invalid forecast counts")
    def aggregate(key):
        return {name: {k: (max if k.startswith("max_") else sum)(r[key][name][k] for r in rows)
                       for k in d} for name, d in rows[0][key].items()}
    totals = {k: sum(x[k] for x in rows) for k in
              ("targets", "projections", "changed_codes", "global_slots", "local_slots")}
    return dict(**totals, documents=len(rows), local_bytes=storage(SMALL),
                global_bytes=sketch_lexical.storage(LONG),
                clipped_loss={k: sum(r["clipped_loss"][k] for r in rows) for k in PATHS},
                paths=aggregate("paths"), composition=aggregate("composition"))
