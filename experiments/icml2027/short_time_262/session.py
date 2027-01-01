"""Private length bindings of the original native and fixed-attention readers."""

from contextlib import contextmanager
from sys import getsizeof
from types import SimpleNamespace

import torch
from torch.utils._pytree import tree_flatten

from aligned_span import run as previous
from aligned_time import session as aligned
from confirmation_training.binding import bind
from fixed_attention import Session as Fixed
from read_time_131 import Session as Native
from . import CONFIG, PREFIX, WIDTH, check


def storage(session):
    """Untimed snapshots of live state. Count each underlying carry storage once."""
    base, index = session.reader.base, session.index
    state = base.state
    check(base.read is None and base.position == state.keys.size(1) * 16
          and len(index._ring) == index.position == session.reader.position
          and index.position <= index._horizon, "unexpected history or unfinished commit")
    leaves = [x for x in tree_flatten(state)[0] if torch.is_tensor(x)]
    check(all(x.device.type == "cpu" for x in leaves), "non-CPU history")
    stores = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in leaves}
    kv = [v for pages in (state.keys, state.values) for v in pages.chunks]
    postings = index._postings
    # Python integers may be shared with the prompt. Count the containers only.
    payload = getsizeof(index) + getsizeof(index._ring) + getsizeof(postings)
    payload += sum(getsizeof(k) + getsizeof(v) for k, v in postings.items())
    return dict(
        neural=base.position, carry_storage_bytes=sum(stores.values()),
        archived_kv_bytes=sum(x.nbytes for x in kv), page_index_bytes=state.index.nbytes,
        archived_id_bytes=sum(x.nbytes for x in state.copy_ids.chunks),
        continuation_ids=index.position, keys=len(postings),
        posting_ids=sum(map(len, postings.values())), container_bytes=payload,
    )


def _watch(cls, records):
    # Used for numerical preflight only. The timed classes never collect memory statistics.
    class Observed(cls):
        def __init__(self, *args):
            super().__init__(*args)
            records.append(storage(self))

        def _append(self, value):
            super()._append(value)
            if self.reader.base.position % 32 == 0:
                records.append(storage(self))

    return Observed


def _prepared(fixed):
    def start(net, x, key, incremental):
        check(incremental is True, "expected incremental projections")
        return fixed(net, x, key)

    class Request(aligned._Aligned):
        __init__ = bind(aligned._Aligned.__init__, _start=start)

    class Owner(aligned._Owner):
        session = bind(aligned._Owner.session, _Session=Request)

    return contextmanager(bind(aligned.prepared.__wrapped__, _Prepared=Owner))


def readers(config=CONFIG, prefix=PREFIX, width=WIDTH):
    """The same constructor supports aligned tiny generated tests with shorter lengths."""
    check(set(config) == {"S", "L"} and config["L"] == (prefix, 2)
          and 0 < config["S"][0] < prefix and config["S"][1] == 2
          and prefix % 32 == config["S"][0] % 32 == 0 and width == prefix + 256,
          "incompatible two-read geometry")
    prefill = bind(Native.__init__, CONFIG=config, PREFIX=prefix, WIDTH=width)

    class Original(Native):
        __init__ = prefill

    class Cached(Fixed):
        __init__ = bind(Fixed.__init__, _prefill=prefill)

    def inspect(net, key, x, y, *, candidate, repeat):
        records = []
        fixed = _watch(Cached, records)
        examine = bind(previous.inspect, CONFIG=config, Fixed=fixed,
                       Native=_watch(Original, records), prepared=_prepared(fixed))
        row = examine(net, key, x, y, candidate=candidate, repeat=repeat)
        check(len(records) == 3, "missing prefill or completed block")
        return dict(row, storage=records)

    return SimpleNamespace(
        compare=bind(previous.compare, inspect=inspect),
        timed=bind(previous.timed, CONFIG=config, prepared=_prepared(Cached)),
    )
