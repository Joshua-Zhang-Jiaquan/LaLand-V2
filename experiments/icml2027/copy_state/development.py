"""Apply the frozen training fits to the existing four-domain panel. CPU only."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from data import sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation.long_context import digest
from remote_cues import __main__ as parent, intervention
from window_gain import fractions, summary

from . import __main__ as train
from . import check, dense, extract, literal, Record, training
from .controls import ALL, CONTRASTS, predict

HERE = Path(__file__).parent
REPORT = "1d0ba26d3ece96135b90bb84197032a5e5d56fae79711a85bba54177e46e2693"
VERIFY = "23e839574beccf64315db93a0bef12d4883586ca55e18436c532958843e8306e"
DOMAINS = ("english", "chinese", "math", "qa")
WIDTHS = ("4K", "16K")
N = 59
CHECKS = (0, N, 2 * N, 3 * N)
TOTAL = N * 4


def fixed():
    a = HERE / "evidence/training-2048.json"
    b = HERE / "evidence/training-2048.dense.json"
    check(sha(a) == REPORT and sha(b) == VERIFY, "changed results")
    report = json.loads(a.read_bytes())
    proof = json.loads(b.read_bytes())
    check(
        report["binding"] == train.registration()
        and report["results"]["eligible_development"] is True
        and proof["aggregate"] == REPORT
        and proof["receipt"] == report["receipt"]
        and proof["eligible_development"] is True
        and proof["numpy"] == str(np.__version__)
        and max(max(x["max_absolute_nats"].values()) for x in proof["audit"]) < 1e-8,
        "training fit or verification mismatch",
    )
    return report["results"]["fits"]


def check_inputs(pilot, docs):
    groups, pin = training.sample(pilot)
    check(pin == train.DATA, "calibration rows changed")
    key = training.unique([x for group in groups for x in group] + list(docs))
    check(len(docs) == TOTAL, "wrong development size")
    return key


def guarded(model, x, suffix):
    p = intervention.prepare(model, x, suffix)
    dense.addresses(x, p[1], p[2][5])
    return p


checked_extract = torch.inference_mode()(
    bind(extract.extract.__wrapped__, prepare=guarded)
)


def material(root, pilot):
    weights = fixed()
    path, base, docs, reference = parent.verified(
        root, pilot, 2048, "F2", train.CHECKPOINT
    )
    combined = check_inputs(pilot, docs)
    check(
        base["identity"]["source"] == train.SOURCE
        and base["identity"]["release"] == train.RELEASE,
        "different source or release",
    )
    code = digest(
        [
            sha(p)
            for p in (
                HERE / "DEVELOPMENT.md",
                Path(__file__),
                Path(dense.__file__),
                Path(literal.__file__),
                Path(fractions.__code__.co_filename),
            )
        ]
    )
    header = dict(
        version="frozen-copy-state-v1",
        split="development",
        parent=base,
        ordered_inputs=combined,
        training=REPORT,
        verification=VERIFY,
        code=code,
        numpy=str(np.__version__),
    )
    return weights, path, header, docs, reference


def score(model, doc, ordinal, fits):
    values = []
    for j, width in enumerate((4096, 16384)):
        tokens = torch.from_numpy(doc[-width:].astype(np.int64)).unsqueeze(0)
        stats, discrepancy = checked_extract(model, tokens)
        proof = (
            dense.verify(model, tokens, Record(*stats), fits)
            if ordinal in CHECKS
            else None
        )
        values.append(
            dict(stats=train.pack(ordinal * 2 + j, stats, discrepancy), proof=proof)
        )
    return values


def packet(rows):
    tot = len(rows)
    check(tot == TOTAL, "missing documents")
    scores = {}
    errors = []
    proofs = []
    for j, label in enumerate(WIDTHS):
        items = []
        for i, row in enumerate(rows):
            check(
                len(row) == 2 and set(row[j]) == {"stats", "proof"},
                "wrong statistic inventory",
            )
            x, drift = train.unpack(i * 2 + j, row[j]["stats"])
            proof = row[j]["proof"]
            if i in CHECKS:
                check(
                    proof["width"] == (4096, 16384)[j]
                    and proof["cuts_passed"] == [0, 11]
                    and proof["scored"] == 256
                    and max(proof["max_absolute_nats"].values()) < 1e-8
                    and set(proof["max_absolute_nats"])
                    == {*ALL, "C_minus_D", "A_minus_D"}
                    and proof["max_normalization_error"] < 1e-10
                    and proof["deployed_max_absolute_nats"] <= 0.0002,
                    "invalid dense proof",
                )
                proofs.append(proof)
            else:
                check(proof is None, "unplanned checks")
            errors.append(drift)
            items.append(x)
        scores[label] = Record(*np.stack(items, axis=1))
    return scores, dict(
        probes=len(proofs),
        max_deployed_error=max(errors),
        max_dense_error=max(max(t["max_absolute_nats"].values()) for t in proofs),
    )


def effects(values, reference):
    gpu = np.asarray(reference, dtype=np.float64)
    check(gpu.shape == (TOTAL, 2) and np.isfinite(gpu).all(), "missing GPU reference")
    stats, diagnostics = {}, {}
    rng = np.random.default_rng(42)
    weights = [fractions(N, rng) for _ in DOMAINS]
    for j, k in enumerate(WIDTHS):
        check(
            tuple(values[k]) == ALL
            and all(
                a.shape == (TOTAL, 8, 32) and np.isfinite(a).all()
                for a in values[k].values()
            ),
            "wrong losses",
        )
        delta = values[k]["A"].mean((1, 2)) - gpu[:, j]
        diagnostics[k] = dict(
            signed=float(delta.mean()),
            mean_absolute=float(abs(delta).mean()),
            max_absolute=float(abs(delta).max()),
        )
        check(
            diagnostics[k]["mean_absolute"] < 0.02
            and diagnostics[k]["max_absolute"] < 0.1,
            "GPU mismatch " + str(diagnostics[k]),
        )
        check(
            np.array_equal(values[k]["D"][:, :, 0], values[k]["D_zero"][:, :, 0]),
            "changed initial state",
        )
    for part, slots in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        cols = {}
        for width in WIDTHS:
            for key, v in values[width].items():
                cols[width, key] = v[:, :, slots].mean((1, 2))
            for a, b in CONTRASTS:
                cols[width, a + "_minus_" + b] = cols[width, a] - cols[width, b]
            check(
                np.allclose(
                    cols[width, "C_minus_D"],
                    cols[width, "C_minus_D_zero"] + cols[width, "D_zero_minus_D"],
                    rtol=0,
                    atol=1e-12,
                ),
                "inconsistent decomposition",
            )
        for a, b in CONTRASTS:
            k = a + "_minus_" + b
            cols["16K_minus_4K", k] = cols["16K", k] - cols["4K", k]
        for key in ALL:
            cols["4K_minus_16K", key] = cols["4K", key] - cols["16K", key]
        check(
            np.allclose(
                cols["16K_minus_4K", "A_minus_D"],
                cols["4K_minus_16K", "D"] - cols["4K_minus_16K", "A"],
                atol=1e-12,
                rtol=0,
            ),
            "wrong context sign",
        )
        x = np.stack(list(cols.values()), axis=1).reshape(4, N, -1)
        draws = sum(w @ block for w, block in zip(weights, x, strict=True)) / 4
        for j, (width, key) in enumerate(cols):
            stats.setdefault(width, {}).setdefault(part, {})[key] = summary(
                x[:, :, j], draws[:, j], DOMAINS
            )
    return dict(effects=stats, reference=diagnostics, draws=10000, seed=42)


def run(root, pilot, private, receipt=None, replay=False):
    fits, path, header, docs, reference = material(root, pilot)
    if not replay:
        private.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not any(private.iterdir())
                and receipt is None
                and not private.is_symlink(),
                "need a new private directory",
            )
            custody.emit(private / "bind.json", header)
    files, chain = parent.snapshot(private, receipt, replay)
    check(files[0] == header, "changed source or fit")
    records = files[1:]
    if len(records) < TOTAL:
        check(not replay, "incomplete evaluation")
        model, identity = load(path, train.CHECKPOINT, 16384)
        check(identity == header["parent"]["identity"], "wrong model")
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for i in range(len(records), TOTAL):
                row = score(model, docs[i], i, fits)
                destination = private / parent.FILES[i + 1]
                custody.emit(destination, row)
                check(custody.consume(chain, destination) == row, "changed scores")
                records.append(row)
                print(
                    i + 1,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    data, checks = packet(records)
    result = effects({k: predict(v, fits) for k, v in data.items()}, reference)
    return dict(
        binding=header,
        receipt=chain.hexdigest(),
        documents=TOTAL,
        targets=TOTAL * 256,
        numerical=checks,
        results=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
