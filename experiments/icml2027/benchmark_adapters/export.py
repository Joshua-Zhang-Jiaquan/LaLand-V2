"""In-memory export preparation. No case discovery, release or inference entry point."""

from dataclasses import dataclass
import hashlib

from benchmarks.verify import check
from .render import (
    CHOICE,
    CODE,
    SOURCE_SHA256,
    canonical,
    digest,
    fingerprint,
    render,
    source,
    text,
)


@dataclass(frozen=True)
class Encoder:
    """The custodian must authenticate the tokenizer and text vocabulary separately."""

    tokenizer_sha256: str
    tokenizer: object
    text_vocab: int
    eos: int
    context: int

    def __post_init__(self):
        check(
            fingerprint(self.tokenizer_sha256)
            and type(self.context) is int
            and self.context > 1
            and type(self.text_vocab) is int
            and self.text_vocab > 1
            and type(self.eos) is int
            and 0 <= self.eos < self.text_vocab,
            "encoder identity",
        )

    def tokens(self, display):
        ids = self.tokenizer.encode(display, add_special_tokens=False).ids
        check(
            ids and all(type(i) is int and 0 <= i < self.text_vocab for i in ids),
            "empty or non-text encoding",
        )
        return ids


def lengths(variant, request, encoder):
    """No truncation. Include candidate continuations or the full generation allowance."""
    spec = source(variant.suite)
    prompt = request["prompt"]
    ids = encoder.tokens(prompt)
    if variant.native_prompt_cap is not None:
        check(len(ids) <= variant.native_prompt_cap, "native prompt cap exceeded")
    options = []
    for label in request.get("choices", ()):
        full = encoder.tokens(prompt + label)
        check(full[: len(ids)] == ids and len(full) > len(ids), "unstable label boundary")
        options.append(tuple(full[len(ids) :]))
    check(len(set(options)) == len(options), "tokenization merged two labels")
    if variant.suite in ("mmlu_pro", "ceval"):
        check(all(len(o) == 1 for o in options), "single-token label required")
    reserved = max(map(len, options), default=spec["limit"])
    check(len(ids) + reserved <= encoder.context, "insufficient model context")
    return len(ids), reserved


def private_target(request, source_id, cluster, reference):
    """Build a separate scoring record. Source IDs never enter the prompt stream."""
    check(text(source_id) and text(cluster), "source or independent sampling unit missing")
    record = {
        "id": request["id"],
        "suite": request["suite"],
        "source_id": source_id,
        "cluster": cluster,
    }
    if request["suite"] in CHOICE:
        check(
            type(reference) is int and 0 <= reference < len(request["choices"]),
            "choice key must be a zero-based index",
        )
        record["answer_index"] = reference
    elif request["suite"] == CODE:
        check(reference is None, "code references remain in the isolated grader")
    else:
        check(
            type(reference) is list and reference and all(map(text, reference)),
            "private answers required",
        )
        if request["suite"] == "longbench_v2":
            check(
                len(reference) == 1 and reference[0] in ("A", "B", "C", "D"),
                "expected one target letter",
            )
        record["references"] = reference
    return record


def prepare(variant, rows, encoder, *, requests, targets):
    """Write two disjoint private byte streams and return a non-authorizing receipt.

    Each row is (opaque source id, independent cluster id, display fields, key).
    Callers must discard both streams on any exception. No prompts are retained here.
    """
    check(requests is not targets, "request and grade streams must be separate")
    for out in (requests, targets):
        check(
            out.writable() and out.seekable() and out.tell() == 0 and out.seek(0, 2) == 0,
            "fresh binary sinks required",
        )
    hashes = [hashlib.sha256(), hashlib.sha256()]
    seen, groups = set(), set()
    min_prompt, max_prompt, max_total = encoder.context, 0, 0
    for ordinal, (source_id, cluster, fields, key) in enumerate(rows):
        request = render(variant, ordinal, fields)
        target = private_target(request, source_id, cluster, key)
        check(source_id not in seen, "duplicate source item")
        seen.add(source_id)
        groups.add(cluster)
        width, reserve = lengths(variant, request, encoder)
        min_prompt = min(width, min_prompt)
        max_prompt = max(width, max_prompt)
        max_total = max(max_total, width + reserve)
        for writer, h, obj in zip((requests, targets), hashes, (request, target), strict=True):
            blob = canonical(obj) + b"\n"
            check(writer.write(blob) == len(blob), "incomplete stream")
            h.update(blob)
    check(seen, "empty export")
    return {
        "state": "prepared",
        "metadata_sha256": SOURCE_SHA256,
        "suite": variant.suite,
        "split": source(variant.suite)["split"],
        "template_sha256": digest(variant.template),
        "export_sha256": hashes[0].hexdigest(),
        "targets_sha256": hashes[1].hexdigest(),
        "tokenizer_sha256": encoder.tokenizer_sha256,
        "eos": encoder.eos,
        "text_vocab": encoder.text_vocab,
        "context": encoder.context,
        "count": len(seen),
        "clusters": len(groups),
        "min_prompt": min_prompt,
        "max_prompt": max_prompt,
        "max_total": max_total,
    }
