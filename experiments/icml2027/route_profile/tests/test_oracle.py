"""Independent generated rows, scalar postings and little-endian layout. CPU only."""

from hashlib import sha256
from random import Random
from struct import pack

import numpy as np

from route_replay.tests.test_causality import _oracle


def order():
    # Seed 45, transfer permutation family, bundle 1. This fixture uses 120 of 128 batches.
    g = Random(2**30 + 13 * 2**20 + 1)
    batches = list(range(128))
    g.shuffle(batches)
    for step in batches[:120]:
        slots = list(range(32))
        g.shuffle(slots)
        for j in slots:
            yield 32 * step + j


def pages(i):
    draw = np.random.Generator(np.random.PCG64([2027, 45, 1, i]))
    ids = draw.integers(248070, size=16384, dtype=np.int64)
    if i % 4 == 0:
        for stop in range(1024, 16385, 1024):
            ids[stop - 40 : stop - 28] = ids[stop - 128 : stop - 116]
    return ids.reshape(-1, 16).tolist()


def reference(i):
    ranked = _oracle(pages(i))
    assert len(ranked) == 512
    return b"".join(pack("<16h", *row) for row in ranked)


def digests():
    indices = list(order())
    assert len(indices) == len(set(indices)) == 3840 and min(indices) >= 0 and max(indices) < 4096
    for rank in range(8):
        h = sha256()
        for i in indices[rank::8]:
            h.update(reference(i))
        yield h.hexdigest()


def test_independent_order_and_inputs():
    from transfer_qualify import fixture

    data = fixture.bundle()
    route = tuple(order())
    assert route == data.part.indices[:3840]
    # Every rank and both row types, including the two end points.
    cases = {0, 3839, *range(32), *range(3808, 3840)}
    for index in sorted(cases):
        ids, _ = data.get(index)
        assert ids.reshape(-1, 16).tolist() == pages(route[index])


def test_scalar_payloads():
    import torch
    from route_profile import probe

    for i in (0, 1, 4092, 4095):
        assert probe.ordered(torch.tensor(pages(i)).reshape(1, -1)) == reference(i)


def tensor_digests():
    import torch
    from route_profile import probe
    from transfer_qualify import fixture

    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    data = fixture.bundle()
    for rank in range(8):
        h = sha256()
        for j in range(rank, 3840, 8):
            ids, _ = data.get(j)
            h.update(probe.ordered(torch.from_numpy(ids).reshape(1, -1)))
        assert h.hexdigest() == probe.EXPECTED[rank]
        yield h.hexdigest()


if __name__ == "__main__":
    from argparse import ArgumentParser

    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--tensor", action="store_true")
    calculate = tensor_digests if cli.parse_args().tensor else digests
    for rank, pin in enumerate(calculate()):
        print(rank, pin, flush=True)
