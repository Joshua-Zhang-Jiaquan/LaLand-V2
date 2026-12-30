"""Conditional risk illustration from immutable public development aggregates only."""

import json

from shared_results import text_release as paired
from signature_dev import text as companion

from .bound import N, sensitivity, document_cap, ceiling


def extract(item):
    rows = item["lengths"]
    if set(rows) != {"4096", "16384"} or any(
        type(row["documents"]) is not int
        or row["documents"] != N
        or row["tokens"] != 256 * N
        or row["blocks"] != 8 * N
        or not row["affected_documents"] <= row["active_blocks"] <= 8 * row["affected_documents"]
        for row in rows.values()
    ):
        raise ValueError("different panel or units")
    return sensitivity(rows["4096"]["affected_documents"], rows["16384"]["affected_documents"])


def review():
    inputs = paired.load()
    paired.check_gate(*inputs)
    data = companion.load()
    companion.review_text(data)
    effects = data["results"]["effects"]
    return dict(
        split="development",
        independent_documents_assumed=True,
        equal_domain_weight=True,
        eligible_for_nomination=False,
        checkpoint="S17 step 512",
        comparator="protected_neural",
        union_bound="min(n,k4+k16)",
        joint_confidence=0.95,
        maximum_per_document_nats_per_token=ceiling(document_cap()),
        inputs=dict(paired=paired.PAIR, earlier_affine=paired.CAL, paired_rules=companion.TEXT),
        results=dict(
            earlier_affine=extract(inputs[1]["results"]),
            paired_affine=extract(effects["affine"]),
            lookup=extract(effects["lookup"]),
        ),
    )


if __name__ == "__main__":
    print(json.dumps(review(), sort_keys=True, indent=2, allow_nan=False))
