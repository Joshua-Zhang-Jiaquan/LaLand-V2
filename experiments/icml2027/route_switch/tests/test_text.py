"""Generated block sums only, no model, corpus or decision weights."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from route_switch import text


def blocks(n, i):
    assert type(n) is type(i) is int and n in (4096, 16384) and 0 <= i < 256
    lexical = [20.0 + i % 11 + j + (n == 4096) for j in range(8)]
    neural = [x + (j + 1) * 0.5 for j, x in enumerate(lexical)]
    copy = [x + (1.5 if j % 2 else -0.5) for j, x in enumerate(neural)]
    return dict(lexical_neural=lexical, protected_neural=neural, protected_copy=copy)


def fixture():
    native, protected = {}, {}
    for n in text.SIZES:
        native[str(n)], protected[str(n)] = [], []
        for i in range(256):
            z = blocks(n, i)
            ids = dict(fingerprint=f"synthetic-{n}-{i}", suffix=f"suffix-{i}")
            native[str(n)].append(dict(**ids, native_nll=sum(z["lexical_neural"])))
            protected[str(n)].append(
                dict(
                    **ids,
                    native_nll=sum(z["protected_neural"]),
                    mixed_nll=sum(z["protected_copy"]),
                )
            )
    traces = [
        (
            None,
            None,
            None,
            [SimpleNamespace(eligible=True, seen=True, lookup=False) for _ in range(16)],
        )
        for _ in range(256)
    ]
    return native, protected, traces


def test_single_accepted_block_uses_its_full_loss_and_paired_draws():
    native, protected, traces = fixture()
    # Second document of the first Chinese batch, sixth chronological block at 4K only.
    traces[64][3][8 + 5].lookup = True
    calls = []

    def replay(n, i):
        calls.append((n, i))
        return blocks(n, i)

    out = text.apply(native, protected, traces, replay)
    assert calls == [(4096, 65)]
    short, long = out["4096"], out["16384"]
    assert short["documents"] == 256 and short["tokens"] == 65536
    assert short["accepted_blocks"] == 1 and short["declined_blocks"] == 2047
    assert short["affected_documents"] == short["mixed_documents"] == 1
    assert short["protected_positions"] == 32 and short["copy_slots"] == 4
    assert short["domains"]["chinese"]["accepted_blocks"] == 1
    assert short["domains"]["english"]["accepted_blocks"] == long["accepted_blocks"] == 0
    # The accepted block's copy delta is +1.5 and protected neural delta is +3.
    # A fraction of the full-document difference would give a different answer.
    effect = short["full"]["contrasts"]["joint_minus_lexical_neural"]
    assert effect["estimate"] == 4.5 / 65536
    assert long["full"]["contrasts"]["joint_minus_lexical_neural"]["estimate"] == 0
    assert (
        short["full"]["contrasts"]["lookup_minus_lexical_neural"]["estimate"]
        == (18 * 256 + 1.5) / 65536
    )
    chinese = short["domains"]["chinese"]["contrasts"]["joint_minus_lexical_neural"]
    assert chinese["estimate"] == 4.5 / 16384
    # Replay direct sampled indices independently, rather than using multinomial weights.
    rng = np.random.default_rng(20261229)
    rng.integers(0, 64, size=(10000, 64))
    multiplicity = (rng.integers(0, 64, size=(10000, 64)) == 1).sum(axis=1)
    for stat, denominator in ((effect, 65536), (chinese, 16384)):
        assert (
            stat["ci95"] == np.quantile(4.5 * multiplicity / denominator, (0.025, 0.975)).tolist()
        )
    assert out["short_minus_full"]["contrasts"]["joint_minus_lexical_neural"] == effect
    serialized = json.dumps(out, allow_nan=False)
    assert "synthetic-" not in serialized and "suffix-" not in serialized


def test_unanimous_and_matched_lengths():
    native, protected, traces = fixture()
    for i in (254, 255):
        for flag in traces[i][3][8:]:
            flag.lookup = True
    out = text.apply(native, protected, traces, None)
    for n in ("4096", "16384"):
        row = out[n]
        assert row["accepted_blocks"] == 8 and row["mixed_documents"] == 0
        assert row["affected_documents"] == row["domains"]["qa"]["affected_documents"] == 1
        assert tuple(row["full"]["cells"]) == ("lexical_neural", "always", "lookup", "joint")
        # Neural adds 18 nats and ID mixing another 4 per full document.
        totals = sum(z["native_nll"] for z in native[n])
        expected = [totals, totals + 22 * 256, totals + 18 * 256 + 4, totals + 22]
        contrasts = row["full"]["contrasts"]
        assert len(contrasts) == 6
        for j, arm in enumerate(text.CELLS):
            assert row["full"]["cells"][arm]["estimate"] == expected[j] / 65536
            for i, earlier in enumerate(text.CELLS[:j]):
                stat = contrasts[f"{arm}_minus_{earlier}"]
                assert stat["estimate"] == (expected[j] - expected[i]) / 65536
    for stat in out["short_minus_full"]["contrasts"].values():
        assert stat == dict(estimate=0, ci95=[0, 0])
    for stat in out["short_minus_full"]["cells"].values():
        assert stat == dict(estimate=8 / 256, ci95=[8 / 256, 8 / 256])


def test_nonconsecutive_accepts_full_length_and_pairing():
    native, protected, traces = fixture()
    for j in (0, 3, 7):
        traces[1][3][j].lookup = True
    out = text.apply(native, protected, traces, blocks)
    assert out["4096"]["accepted_blocks"] == 0
    row = out["16384"]
    assert row["mixed_documents"] == 1 and row["accepted_blocks"] == 3
    # Block zero ties, block three adds 3.5, block seven adds 5.5.
    assert row["full"]["contrasts"]["joint_minus_lexical_neural"]["estimate"] == 9 / 65536
    assert (
        out["short_minus_full"]["contrasts"]["joint_minus_lexical_neural"]["estimate"] == -9 / 65536
    )


def test_never_impute_incomplete_mixed_replays():
    native, protected, traces = fixture()
    traces[0][3][2].lookup = True
    with pytest.raises(ValueError):
        text.apply(native, protected, traces, None)
    sample = blocks(4096, 0)
    bad = [None, {}, {**sample, "extra": []}]
    for key in sample:
        values = sample[key]
        bad.append({**sample, key: values[:-1]})
        for x in (True, float("nan"), float("inf"), -1, values[0] + 1e-5):
            bad.append({**sample, key: [x, *values[1:]]})
    for item in bad:
        with pytest.raises(ValueError):
            text.apply(native, protected, traces, lambda n, i: item)


def test_reject_trace_and_document_corruption_before_replay():
    native, protected, traces = fixture()
    traces[0][3][0].lookup = True

    def forbidden(*args):
        raise AssertionError("premature replay")

    for invalid in (traces[:-1], [*traces[:-1], (*traces[-1][:3], traces[-1][3][:-1])]):
        with pytest.raises(ValueError):
            text.apply(native, protected, invalid, forbidden)
    for item in (
        SimpleNamespace(lookup=1, seen=True, eligible=True),
        SimpleNamespace(lookup=True, seen=False, eligible=True),
    ):
        traces[-1][3][0] = item
        with pytest.raises(ValueError):
            text.apply(native, protected, traces, forbidden)
    traces[-1][3][0] = traces[-1][3][1]
    row = protected["16384"][-1]
    for key, invalid in (("suffix", "other"), ("fingerprint", "other"), ("native_nll", False)):
        original, row[key] = row[key], invalid
        with pytest.raises(ValueError):
            text.apply(native, protected, traces, forbidden)
        row[key] = original
    row["suffix"] = native["16384"][-1]["suffix"] = "both-replaced"
    with pytest.raises(ValueError):
        text.apply(native, protected, traces, forbidden)
