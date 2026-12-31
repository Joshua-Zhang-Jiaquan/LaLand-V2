"""Keep every projection incremental, restore the native attention dimensions."""

from contextlib import contextmanager

from confirmation_training.binding import bind
from fixed_attention import Session
import prepared_incremental as base
from prepared_time import trial as original


def _start(net, x, key, incremental):
    return (Session if incremental else base.Native)(net, x, key)


class _Aligned(base._Session):
    __init__ = bind(base._Session.__init__, _start=_start)


class _Owner(base._Prepared):
    session = bind(base._Prepared.session, _Session=_Aligned)


prepared = contextmanager(bind(base.prepared.__wrapped__, _Prepared=_Owner))
new_request = bind(original.original, Incremental=Session)
trial = bind(original.trial, prepared=prepared, original=new_request)
