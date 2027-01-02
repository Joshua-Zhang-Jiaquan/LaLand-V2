"""Distinct private file names, original externally witnessed durable protocol."""

from confirmation_training.binding import bind
from ordinary_terms import archive

from . import BLOCKS

FILES = ("bind.json",) + tuple(f"query-{i:02d}.json" for i in range(BLOCKS))
prefix = bind(archive.prefix, FILES=FILES)
append = bind(archive.append, FILES=FILES)
