"""Verify two local tokenizer files without reading any training or benchmark strings."""

import json

from .snapshot import ASSIGNED, CANDIDATE, NEX, REFERENCE, check, checksum, compact
from hashlib import sha256


def profile(path, digest, expected):
    check(checksum(path) == digest, "different tokenizer")
    body = json.loads(path.read_bytes())
    added = body.pop("added_tokens")
    bpe = body["model"]
    vocab = bpe.pop("vocab")
    merges = bpe.pop("merges")
    check(
        bpe["type"] == "BPE" and len(vocab) == 248044 and set(vocab.values()) == set(range(248044)),
        "noncontiguous BPE",
    )
    check(
        [x["id"] for x in added] == list(range(248044, expected))
        and len(set(x["content"] for x in added)) == len(added),
        "unexpected added tokens",
    )
    # An explicit false appears only on the Nex side. Retain its presence bit.
    explicit = "ignore_merges" in bpe
    check(bpe.pop("ignore_merges", False) is False, "different merge rule")
    return (
        dict(
            vocabulary=sha256(compact(vocab)).hexdigest(),
            merges=sha256(compact(merges)).hexdigest(),
            settings=sha256(compact(body)).hexdigest(),
        ),
        added,
        explicit,
    )


def compare(reference, candidate):
    import tokenizers

    a, x, left = profile(reference, REFERENCE, ASSIGNED)
    b, y, right = profile(candidate, NEX, CANDIDATE)
    check(
        a == b and y[: len(x)] == x and not left and right and len(y) == len(x) + 4,
        "changed shared vocabulary or tokenizer processing",
    )
    extra = y[len(x) :]
    check(all(item["special"] is False for item in extra), "unexpected extra token kind")
    sizes = []
    for path, n in ((reference, ASSIGNED), (candidate, CANDIDATE)):
        model = tokenizers.Tokenizer.from_file(str(path))
        check(
            model.get_vocab_size(False) == 248044 and model.get_vocab_size(True) == n,
            "tokenizer runtime disagrees",
        )
        counts = []
        for entry in extra:
            value = entry["content"]
            ids = model.encode(value, add_special_tokens=False).ids
            check(
                ids
                and all(0 <= v < n for v in ids)
                and (n != CANDIDATE or ids == [entry["id"]])
                and model.decode(ids, skip_special_tokens=False) == value,
                "wrong ID or failed round trip",
            )
            counts.append(len(ids))
        sizes.append(counts)
        del model
    check(sizes == [[4, 4, 3, 3], [1, 1, 1, 1]], "encoding lengths changed")
    return dict(
        reference=REFERENCE,
        candidate=NEX,
        tokenizers=tokenizers.__version__,
        shared_model_rows=248044,
        shared_added=len(x),
        shared_ids=ASSIGNED,
        vocabulary=a["vocabulary"],
        merges=a["merges"],
        settings=a["settings"],
        additional_ids=[v["id"] for v in extra],
        special=False,
        explicit_ignore_merges=dict(reference=left, candidate=right),
        ignore_merges=False,
        token_counts=dict(reference=sizes[0], candidate=sizes[1]),
        verified_round_trips=8,
        cases_opened=False,
        weights_loaded=False,
    )
