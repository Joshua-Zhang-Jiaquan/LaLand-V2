"""Keep dense scalar scoring while sharing older vector products across events."""

from dataclasses import dataclass

import numpy as np

from archive_pack import unpack, validate
from confirmation_training.binding import bind
import semantic_crop

PRIOR = 12_288
LOCAL = 4_096
WIDTH = 640
TARGETS = 256
EXACT = ("D", "V", "W", "B", "Q")
MODES = {"Zero": "zero", "Global": "global", "Time": "time", "Cluster": "cluster",
         "Swap": "cluster", "TimeAll": "time", "ClusterAll": "cluster", "SwapAll": "cluster"}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _features(a, n):
    _need(isinstance(a, np.ndarray) and a.dtype == np.float32 and a.shape == (n, WIDTH)
          and np.isfinite(a).all(), "expected finite FP32 hidden states")


def _surprise(x, n):
    _need(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.shape == (n,)
          and np.isfinite(x).all() and x.min() >= 0. and x.max() <= 16., "invalid surprise")


def write(hidden, accepted, matrices, surprise, *, rotate=False):
    """Charge this step at write time. Rotation is an offline control after the archive closes."""
    n = len(hidden)
    _features(hidden, n)
    projection, short, member, table = matrices
    _need(type(rotate) is bool and n > 0 and n % 128 == 0, "expected complete earlier pages")
    _need(accepted.dtype.kind in "iu" and accepted.shape == (n,)
          and accepted.min() >= 0 and accepted.max() < len(table) == len(member), "incorrect write labels")
    result = np.empty(n, dtype=np.float32)
    for start in range(0, n, 1024):
        rows = slice(start, min(start+1024, n))
        current = hidden[rows] if not rotate else hidden[(np.arange(rows.start, rows.stop)+n//2) % n]
        ids = accepted[rows]
        latent = current @ projection
        a = latent @ short
        high = a.max(1)
        a -= high[:, None]
        np.exp(a, out=a)
        reference = high + np.log(a.sum(1))
        realized = np.einsum("ij,ij->i", table[ids], latent)
        result[rows] = surprise(reference-realized, member[ids])
    _surprise(result, n)
    return result


def quantized(x):
    """A matched write-only ablation, also used to check the archived byte codes."""
    _surprise(x, len(x))
    return (np.rint(x.astype(np.float64)*255./16.)*16./255.).astype(np.float32)


@dataclass(frozen=True)
class _Store:
    keys: np.ndarray
    index: np.ndarray
    old: np.ndarray
    global_opportunities: bool

    def __post_init__(self):
        n = len(self.index)
        _features(self.keys, len(self.keys))
        _surprise(self.old, n)
        _need(n > 0 and self.index.dtype == np.int32 and self.index.shape == (n,)
              and self.index.min() >= 0 and self.index.max() < len(self.keys), "invalid selector")


def decoded(packed, path):
    """Decode without retaining or reading the original older keys."""
    _need(path in MODES, "invalid compressed path")
    validate(packed, MODES[path])
    keys, index, old = unpack(packed)
    if path.startswith("Swap"):
        index = np.roll(index.reshape(-1, 128), 64, axis=1).reshape(-1)
    return _Store(keys, index, old, path.endswith("All"))


def reference(path, earlier, surprise, mismatched):
    """Two independent rotations and an exact-key precision intervention."""
    _need(path in EXACT and len(earlier) % 128 == 0, "invalid full archive path")
    n = len(earlier)
    index = np.arange(n, dtype=np.int32)
    if path in ("V", "B"):
        index = np.roll(index, n//2)
    old = mismatched if path in ("W", "B") else surprise
    if path == "Q":
        old = quantized(old)
    _features(earlier, n)
    _surprise(old, n)
    return _Store(earlier, index, old, False)


def dot(current, centers, selectors):
    # Both inputs have already been divided by sqrt(width) as in F2.
    compact = current @ centers.T
    return compact[:, selectors]


class _Gather:
    """One latent or normalizer per center. Expand only the requested opportunity rows."""

    def __init__(self, values, index):
        self.values, self.index = values, index

    def __getitem__(self, rows):
        return self.values[self.index[rows]]


def _address(t, recent, store, matrices, words, ordinal, n):
    width = len(store.index)
    _need(len(ordinal) == width+len(recent) and 0 < n <= len(recent)-2, "wrong history width")
    local = t.address(recent, words, ordinal[width:], n, matrices)
    a = t.cc.keys(recent[-n-2:], "dot")
    b = t.cc.keys(store.keys, "dot")
    before = dot(a, b, store.index)
    return dict(dot=np.concatenate((before, local["dot"]), axis=1),
                old=np.concatenate((store.old, local["old"])), now=local["now"],
                indices=np.concatenate((ordinal[:width], local["indices"])))


def _expanded_opportunity(t, parent, recent, store, ids, mode, bundle, matrices):
    """Global evidence using the original ordered event list and packed latent rows."""
    o, words = parent["ordinal"], parent["r"]["words"]
    context, fields = t.diversity.extract(o, ids)
    projection, short, inside, raw = matrices
    nc = len(store.keys)
    index = np.concatenate((store.index, np.arange(nc, nc+len(recent), dtype=np.int32)))
    _need(len(index) == len(o), "opportunity position mismatch")
    vectors = np.concatenate((store.keys, recent))
    project = vectors @ projection
    latent = _Gather(project, index)
    normal = _Gather(t.op.shortlist(project, short), index)
    scaled = t.cc.keys(vectors, "dot")
    start = len(o)-len(ids)
    result = {}
    selected = t.pack.prescriptions(bundle, mode)
    styles = [k for k in t.op.STYLES
              if k == "nearest" or any(a == "opportunity" and
                                        bundle[a]["models"][b]["style"] == k
                                        for a, b in selected.values())]
    names = None
    for j in range(0, len(ids), 32):
        rows = np.arange(j, min(j+32, len(ids)))
        sim = dot(scaled[index[start+rows]], scaled, index)
        for style in styles:
            part, labels = t.op.calculate(latent, normal, inside, raw, words, o, sim, ids[rows],
                                          start+j, np.arange(len(rows)), style)
            if names is None:
                names = labels
            _need(tuple(names) == tuple(labels) and part.shape == (len(rows), 64, len(names))
                  and part.dtype == np.int8, "opportunity features drift")
            if style not in result:
                result[style] = np.empty((len(ids), 64, len(names)), np.int8)
            result[style][rows] = part
    _need("nearest" in result, "missing opportunity features")
    return dict(context=context, names=np.array(fields)), dict(names=np.array(names), **result)


class Reader:
    """Dependency adapter for the original frozen contextual model. No model or source lookup."""

    def __init__(self, t, parent, recent, store, matrices):
        _features(recent, LOCAL)
        _need(len(store.index) == PRIOR and len(parent["ordinal"]) == PRIOR+LOCAL, "wrong archive")
        _need(parent["parent"].shape == (TARGETS, len(parent["r"]["words"])), "wrong native trace")
        self.t, self.parent, self.recent = t, parent, recent
        self.store, self.matrices = store, matrices

    def address(self, keys, words, o, n, matrices):
        _need(keys is self.recent and matrices is self.matrices and n == TARGETS
              and o is self.parent["ordinal"] and words is self.parent["r"]["words"],
              "wrong model context")
        return _address(self.t, self.recent, self.store, matrices, words, o, n)

    def build(self, profiles):
        run = bind(self.t.build, address=self.address)
        return run(self.parent, self.recent, profiles, self.matrices)

    def evidence(self, ids, mode, bundle):
        if self.store.global_opportunities:
            return _expanded_opportunity(self.t, self.parent, self.recent, self.store, ids,
                                         mode, bundle, self.matrices)
        return semantic_crop.evidence(self.t, self.parent, self.recent, ids, mode, bundle, self.matrices)
