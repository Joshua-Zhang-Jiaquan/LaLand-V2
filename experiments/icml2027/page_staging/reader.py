"""Short generated sparse and hybrid controls with exact selected-page staging.

Each layer has its own history. All tensors remain on CPU throughout.
"""

from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

import model as block
from confirmation_training.binding import bind
from controls import network, sparse
from resident_cache.reader import Reader
from resident_cache.storage import append, require

from .gather import gather


@dataclass(frozen=True)
class History:
    payload: object
    bank: object


class _Call:
    """Lives for one layer call, so no old states retain a writer workspace."""

    def __init__(self, previous, current, storage, extension, tail, meter):
        self.previous = previous
        self.current = current
        self.storage = storage
        self.extend = extension
        self.tail = tail
        self.meter = meter
        self.result = None

    def token_read(self, ids):
        require(self.result is None, "duplicate bank read")
        old = self.previous
        data, bank = gather(
            None if old is None else old.payload._prefix(),
            self.current,
            None if old is None else old.bank,
            ids,
            extend=self.extend,
            tail=self.tail,
            counts=self.meter,
        )
        self.result = History(self.storage, bank)
        return data


def _finish(view):
    if view is None:
        return None
    require(type(view) is _Call and view.result is not None, "missing bank read")
    return view.result


def _wrap(layer, capacity, counts, meter, reuse):
    def staged(q, k, v, past, selection, gamma, adjusted):
        extend = selection.skip != 0
        tail = reuse and (selection.skip + q.size(2)) % 32 != 0

        def write(prev, aligned, complete):
            require(prev is None or type(prev) is History, "unexpected storage")
            old = previous = None if prev is None else prev.payload
            latest = None
            if complete:
                latest = block.pages(aligned[:, :complete])
                old = append(previous, latest, 1, capacity // 16, counts)
                meter["history_write_bytes"] += latest.numel() * latest.element_size()
            if old is None:
                # Preserve native first block with no addressable pages.
                return None
            return _Call(prev, latest, old, extend, tail, meter)

        execute = bind(sparse.sparse, _append=write)
        out, cache, mass = execute(q, k, v, past, selection, gamma, adjusted)
        return out, cache._replace(keys=_finish(cache.keys), values=_finish(cache.values)), mass

    method = bind(network.Layer.forward, sparse=SimpleNamespace(sparse=staged))
    return method.__get__(layer, network.Layer)


class Staged(Reader):
    """Borrow the same unmodified CPU control as resident_cache.Reader."""

    def __init__(self, m, *, capacity, external, reuse=True):
        super().__init__(m, capacity=capacity)
        require(
            m.cfg.family in ("sparse", "hybrid")
            and type(reuse) is bool
            and type(external) is int
            and 1 <= external <= len(m.layers),
            "need a nonempty prefix of sparse or hybrid layers",
        )
        self.external = external
        self.meter = Counter()
        self.layers = tuple(
            (
                _wrap(layer, capacity, self.counts, self.meter, reuse)
                if i < external
                else self.layers[i]
            )
            for i, layer in enumerate(m.layers)
        )

    def export(self, state):
        """Copy visible native histories only. Cached banks are private derived data."""
        self._guard(state, export=True)
        if state is None:
            return None

        def unwrap(field):
            return field.payload if isinstance(field, History) else field

        layers = tuple(
            cache._replace(keys=unwrap(cache.keys), values=unwrap(cache.values))
            for cache in state.layers
        )
        return super().export(state._replace(layers=layers))
