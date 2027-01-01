"""Explicit builds and per-stream handles for bounded F2 continuation prediction."""

from ctypes import CDLL, c_uint
from pathlib import Path
from subprocess import run

from suffix_native import native
from suffix_native.build import CXX

HERE = Path(__file__).resolve().parent


def binding(directory, *, collisions=False):
    """Build in a fresh owner-only temporary directory supplied by the caller."""
    if type(collisions) is not bool:
        raise TypeError("expected a Boolean flag")
    dest = Path(directory) / ("packed_one_bucket.so" if collisions else "packed.so")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    extra = ["-DSUFFIX_FORCE_COLLISIONS"] if collisions else []
    run(
        [*CXX, *extra, "-fPIC", "-shared", HERE / "binding.cpp", "-o", dest],
        check=True,
    )
    return dest


class Library(native.Library):
    """Accept the packed ABI only. Keep local builds from different experiments separate."""

    def __init__(self, path):
        path = Path(path).resolve(strict=True)
        check = CDLL(str(path))
        version = getattr(check, "suffix_packed_abi", None)
        if version is None:
            raise ValueError("missing packed ABI")
        version.argtypes, version.restype = [], c_uint
        if version() != 1:
            raise ValueError("unexpected packed ABI")
        super().__init__(path)


def _validate(x):
    if type(x) is not int or not 0 <= x < 1 << 18:
        raise ValueError("expected an integer token between 0 and 262143")
    return x


class Index(native.Index):
    """Newest four observed successors, extending matches to at most 16 tokens."""

    def __init__(self, horizon, *, library):
        if type(horizon) is not int or not 16 <= horizon <= 524288:
            raise ValueError("expected an integer horizon from 16 through 524288")
        if not isinstance(library, Library):
            library = Library(library)
        super().__init__(horizon, library=library)

    def append(self, token):
        super().append(_validate(token))

    def extend(self, tokens):
        """Validate before each 4,096-ID commit. Earlier complete batches remain visible."""
        _ = self._handle
        super().extend(map(_validate, tokens))
