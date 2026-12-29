"""Bind explicit dependencies to private copies of frozen Python functions."""

from types import FunctionType

from data import check


def bind(fn, **dependencies):
    """Keep the audited bytecode and replace only listed global lookups in a private copy.

    No module dictionary, closure or process-wide setting is modified. Refuse
    renamed or removed hooks on a future dependency upgrade.
    """
    check(
        type(fn) is FunctionType
        and not fn.__closure__
        and dependencies.keys() <= set(fn.__code__.co_names)
        and dependencies.keys() <= fn.__globals__.keys(),
        "incompatible frozen function",
    )
    copy = FunctionType(
        fn.__code__, {**fn.__globals__, **dependencies}, fn.__name__, fn.__defaults__
    )
    copy.__kwdefaults__ = fn.__kwdefaults__
    return copy
