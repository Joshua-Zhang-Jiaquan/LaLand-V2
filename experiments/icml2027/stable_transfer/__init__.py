"""Frozen comparison using the qualified scoring paths only after separate approval."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from confirmation_training.binding import bind
from copy_late import fit
from copy_state import check, development as original, Record
from copy_state.controls import ALL, predict
from donor_65.members import read, sha
import stable_copy as arithmetic
from stable_copy import LIMIT, audit, protocol, score as scorer
from window_gain import digest, fractions, summary

HERE = Path(__file__).parent
OUT = HERE.parent / "stable_copy" / "evidence"
COUNTS = {"all": 512, "prefix": 103, "stopped": 1, "remainder": 408}
GO = "frozen-development-only"


def normalize(scores, dim=-1):
    """Validate the entire vocabulary, including unobserved classes."""
    values = arithmetic.normalize(scores, dim=dim)
    lo, hi = torch.aminmax(values)
    check(
        torch.isfinite(lo) and torch.isfinite(hi),
        "nonfinite vocabulary class after normalization",
    )
    return values


combine = bind(arithmetic.CopyHead.combine, F=SimpleNamespace(log_softmax=normalize))
tile = bind(arithmetic.evaluate_tile, normalize=normalize, combine=combine)
observe = torch.inference_mode()(bind(scorer.observe.__wrapped__, evaluate_tile=tile))
literal_one = bind(audit.one, combine=combine, normalize=normalize)
verify = torch.inference_mode()(bind(audit.verify.__wrapped__, one=literal_one))


def implementation():
    ordered = (
        __file__,
        HERE / "__main__.py",
        original.__file__,
        original.train.__file__,
        original.train.training.__file__,
        original.parent.__file__,
        original.parent.take.__code__.co_filename,
        original.parent.layout.__file__,
        original.parent._file.__code__.co_filename,
        original.custody.__file__,
        original.load.__code__.co_filename,
        original.intervention.__file__,
        original.extract.__file__,
        audit.__file__,
        audit.dense.__file__,
        audit.literal.__file__,
        scorer.__file__,
        protocol.__file__,
        arithmetic.__file__,
        arithmetic.CopyHead.combine.__code__.co_filename,
        predict.__code__.co_filename,
        fractions.__code__.co_filename,
        check.__code__.co_filename,
        bind.__code__.co_filename,
    )
    return digest(
        [original.custody.implementation(4), *[sha(Path(p)) for p in ordered]]
    )


def schema():
    return digest(
        [
            sha(Path(p))
            for p in (
                audit.__file__,
                audit.dense.__file__,
                audit.literal.__file__,
                protocol.HERE / "DESIGN.md",
            )
        ]
    )


def check_proof(proof, width, key):
    names = {*ALL, "C_minus_D", "A_minus_D"}
    values = proof["max_absolute_nats"]
    check(
        proof["width"] == width
        and proof["scored"] == 256
        and proof["cuts_passed"] == [0, 11]
        and set(values) == names
        and all(0 <= v < 1e-8 for v in values.values())
        and 0 <= proof["max_normalization_error"] < 1e-10
        and 0 <= proof[key] <= LIMIT,
        "incomplete literal verification",
    )


def qualify(report, proof, expected):
    audit.eligible(report)
    check(
        proof["split"] == "training"
        and proof["aggregate"] == expected
        and proof["receipt"] == report["receipt"]
        and proof["numpy"] == str(np.__version__)
        and proof["torch"] == str(torch.__version__)
        and proof["threshold"] == LIMIT
        and proof["source"] == schema()
        and len(proof["audit"]) == 3,
        "training evidence mismatch",
    )
    for k, n in COUNTS.items():
        subset = report["numerical"][k]
        check(
            subset["records"] == n and subset["targets"] == n * 256,
            "training subset incomplete",
        )
    for item, label, width in zip(
        proof["audit"], ("screen", "early", "early"), (16384, 16384, 4096), strict=True
    ):
        check(item["cohort"] == label, "reference cohort changed")
        check_proof(item, width, "stable_max_absolute_nats")


def authorize(pin):
    decision = read(HERE / "decision.json", pin)
    check(
        set(decision)
        == {"decision", "design", "fit", "audit", "receipt", "implementation"}
        and decision["implementation"] == implementation()
        and decision["decision"] == GO
        and decision["design"] == sha(HERE / "DESIGN.md"),
        "development registration missing",
    )
    report = read(OUT / "training-8834.json", decision["fit"])
    proof = read(OUT / "training-8834.audit.json", decision["audit"])
    check(decision["receipt"] == report["receipt"], "wrong training chain")
    qualify(report, proof, decision["fit"])
    return decision, (report["results"]["fits"], original.fixed())


def material(root, pilot, pin):
    registration, weights = authorize(pin)
    path, base, docs, reference = original.parent.verified(
        root, pilot, 8834, "F2", fit.CHECKPOINT
    )
    combined = original.check_inputs(pilot, docs)
    ident = base["identity"]
    check(
        ident["source"] == original.train.SOURCE
        and ident["release"] == original.train.RELEASE
        and ident["step"] == 8834
        and ident["checkpoint"] == fit.CHECKPOINT
        and ident["seed"] == 42
        and ident["arm"] == "F2"
        and ident["cycle"] == 4,
        "wrong late model",
    )
    code = registration["implementation"]
    header = dict(
        version="stable-copy-late-development-v1",
        split="development",
        parent=base,
        ordered_inputs=combined,
        training=registration,
        decision=pin,
        early_fit=original.REPORT,
        early_audit=original.VERIFY,
        code=code,
        numpy=str(np.__version__),
        torch=str(torch.__version__),
    )
    return weights, path, header, docs, reference


def score(model, doc, ordinal, fits):
    row = []
    for j, width in enumerate((4096, 16384)):
        x = torch.from_numpy(doc[-width:].astype(np.int64))[None]
        raw, diagnostic = observe(model, x)
        protocol.validate(diagnostic)
        error = max(diagnostic[k] for k in protocol.ERRORS[:3])
        check(error <= LIMIT, "new scoring bounds failed")
        proof = None
        if ordinal in original.CHECKS:
            proof = verify(model, x, Record(*raw), fits[0])
            check_proof(proof, width, "deployed_max_absolute_nats")
        row.append(
            dict(
                stats=original.train.pack(ordinal * 2 + j, raw, error),
                diagnostic=diagnostic,
                proof=proof,
            )
        )
    return row


def packet(rows):
    check(len(rows) == original.TOTAL, "missing examples")
    cleaned = []
    diagnostics = []
    for i, row in enumerate(rows):
        check(len(row) == 2, "missing length")
        items = []
        for j, item in enumerate(row):
            check(set(item) == {"stats", "proof", "diagnostic"}, "wrong private keys")
            measures = item["diagnostic"]
            protocol.validate(measures)
            peak = max(measures[k] for k in protocol.ERRORS[:3])
            check(
                peak == item["stats"]["error"] and peak <= LIMIT, "replay bound changed"
            )
            if i in original.CHECKS:
                check_proof(
                    item["proof"], (4096, 16384)[j], "deployed_max_absolute_nats"
                )
            items.append(dict(stats=item["stats"], proof=item["proof"]))
            diagnostics.append(measures)
        cleaned.append(items)
    data, checks = original.packet(cleaned)
    info = dict(
        probes=checks["probes"],
        max_dense_error=checks["max_dense_error"],
        stable_error=checks["max_deployed_error"],
        paths=protocol.summarize(diagnostics),
        by_width={
            tag: protocol.summarize(diagnostics[i::2])
            for i, tag in enumerate(original.WIDTHS)
        },
    )
    return data, info


def both(r, fits):
    return tuple(predict(r, coeff) for coeff in fits)


def effects(values, reference):
    current = {k: v[0] for k, v in values.items()}
    older = {k: v[1] for k, v in values.items()}
    result = original.effects(current, reference)
    rng = np.random.default_rng(42)
    resampling = [fractions(original.N, rng) for _ in original.DOMAINS]
    deltas = {}
    for width in original.WIDTHS:
        late, early = current[width], older[width]
        check(
            np.array_equal(late["A"], early["A"])
            and np.array_equal(early["D"][:, :, 0], early["D_zero"][:, :, 0]),
            "unpaired calibration",
        )
        x = (
            np.stack(
                [
                    early["C"] - early["D"],
                    early["D"] - late["D"],
                    early["C"] - late["C"],
                ],
                axis=-1,
            )
            .mean((1, 2))
            .reshape(4, original.N, 3)
        )
        draws = sum(w @ part for w, part in zip(resampling, x, strict=True)) / 4
        deltas[width] = {
            name: summary(x[:, :, j], draws[:, j], original.DOMAINS)
            for j, name in enumerate(
                (
                    "early_C_minus_early_D",
                    "early_D_minus_late_D",
                    "early_C_minus_late_C",
                )
            )
        }
    main = result["effects"]["16K"]["all"]
    return dict(
        result,
        earlier_coefficients=deltas,
        local_criteria_met=all(
            main[k]["ci95"][0] > 0 for k in ("C_minus_D", "A_minus_D", "D_zero_minus_D")
        ),
    )


def evaluate(root, pilot, private, pin, receipt=None, replay=False):
    def approved(root, pilot):
        return material(root, pilot, pin)

    checked = bind(
        original.run,
        material=approved,
        score=score,
        packet=packet,
        predict=both,
        effects=effects,
        train=SimpleNamespace(CHECKPOINT=fit.CHECKPOINT),
    )
    return checked(root, pilot, private, receipt, replay)
