"""Small generated inputs only. The oracle evaluates individual bits with Python ints."""

import numpy as np
import pytest

from prompt_codes.encode import _CHUNK, encode, storage


def scalar(words, slots, table, t, stages):
    code = 0
    for bit in range(64):
        total = 0
        for lag in range(1, min(t, 1 if stages == 1 else 16) + 1):
            if lag == 1:
                bank, weight = 0, 12
            elif lag <= 4:
                bank, weight = 1, 4
            else:
                bank, weight = 2, 1
            slot = int(slots[int(words[t - lag])])
            total += weight * int(table[bank, slot, bit])
        if total >= 0:
            code |= 1 << bit
    return code


def generated(n):
    rng = np.random.default_rng(31415)
    slots = rng.integers(4096, size=248070, dtype=np.uint16)
    table = rng.integers(-16384, 16385, size=(3, 4096, 64), dtype=np.int16)
    words = rng.integers(248070, size=n, dtype=np.uint32)
    return words, slots, table


@pytest.mark.parametrize("stages", [1, 3])
def test_scalar_and_isolation(stages):
    words, slots, table = generated(39)
    words[0] = 248069
    slots[248069] = 4095
    # Reverse and freeze all arrays so contiguity and writability are unnecessary.
    words, slots, table = words[::-1], slots[::-1], table[:, :, ::-1]
    for a in (words, slots, table):
        a.flags.writeable = False
    expected = [scalar(words, slots, table, i, stages) for i in range(len(words))]
    actual = encode(words, slots, table, stages=stages)
    assert actual.shape == words.shape and actual.dtype == np.dtype("<u8")
    assert actual.tolist() == expected
    for t in (0, 1, 4, 5, 16, 17, 38):
        changed = words.copy()
        changed[t:] = 0
        np.testing.assert_array_equal(encode(changed, slots, table, stages=stages)[:t + 1],
                                      actual[:t + 1])
        np.testing.assert_array_equal(encode(words[:t + 1], slots, table, stages=stages),
                                      actual[:t + 1])


def test_bit_order_boundaries_and_ties():
    words = np.array([248069, 0, 1], np.uint32)
    slots = np.zeros(248070, np.uint16)
    slots[248069] = 4095
    table = np.zeros((3, 4096, 64), np.int16)
    assert storage() == slots.nbytes + table.nbytes == 2069004
    assert type(storage()) is int
    table[0, 4095] = -16384
    table[0, 4095, [0, 7, 8, 63]] = [0, 16384, 1, 0]
    # Exact cancellation at bit 1 on the third prediction.
    table[0, 0] = -1
    table[1, 4095, :3] = [2, 3, 4]
    actual = encode(words, slots, table)
    assert actual.tobytes() == b"\xff" * 8 + bytes.fromhex("8101000000000080 0600000000000000")
    assert int(encode(words, slots, table, stages=1)[2]) == 0


def test_lag_support_and_oversized_int16_products():
    words = np.zeros(33, np.uint32)
    slots = np.zeros(248070, np.uint16)
    slots[1] = 1
    table = np.zeros((3, 4096, 64), np.int16)
    table[:, 1, :3] = np.diag([-16384] * 3)
    words[0] = 1
    assert [int(x) & 7 for x in encode(words, slots, table)] == (
        [7, 6] + [5] * 3 + [3] * 12 + [7] * 16)
    assert [int(x) & 7 for x in encode(words, slots, table, stages=1)] == [7, 6] + [7] * 31
    words[:] = 1
    table[:, 1, 3] = [16384, -16384, 0]
    table[:, 1, 4] = [-16384, 0, 16384]
    table[:, 1, 5] = [16383, -16384, 0]
    assert int(encode(words, slots, table)[16]) & 63 == 24


@pytest.mark.parametrize("stages", [1, 3])
def test_chunk_carry_and_final_singleton(stages):
    words, slots, table = generated(2 * _CHUNK + 2)
    actual = encode(words, slots, table, stages=stages)
    for t in (_CHUNK - 1, _CHUNK, _CHUNK + 1, _CHUNK + 2, _CHUNK + 16,
              2 * _CHUNK, 2 * _CHUNK + 1):
        assert int(actual[t]) == scalar(words, slots, table, t, stages)
    # A changed token has left the finite history at t + 17.
    changed = words.copy()
    changed[_CHUNK] = 248069
    edited = encode(changed, slots, table, stages=stages)
    np.testing.assert_array_equal(actual[:_CHUNK + 1], edited[:_CHUNK + 1])
    np.testing.assert_array_equal(actual[_CHUNK + 17:], edited[_CHUNK + 17:])


def test_reject_malformed_inputs_even_in_unused_banks():
    args = generated(3)
    for i, x in enumerate(args):
        for bad in (None, x.astype(np.int32), x[None], x[:-1] if i else x[:0]):
            changed = list(args)
            changed[i] = bad
            with pytest.raises(ValueError):
                encode(*changed)
    with pytest.raises(ValueError):
        encode(np.zeros(524289, np.uint32), *args[1:])
    for stages in (0, 2, 4, 1.0, "3", True, np.int64(1)):
        with pytest.raises(ValueError):
            encode(*args, stages=stages)
    for i, value in ((0, 248070), (1, 4096), (2, 16385), (2, -16385), (2, -32768)):
        changed = list(args)
        changed[i] = changed[i].copy()
        changed[i].flat[-1] = value
        with pytest.raises(ValueError):
            encode(*changed, stages=1)
