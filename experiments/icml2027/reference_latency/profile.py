"""Measure the first observable text ID during one additional greedy reference pass."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

import torch

from benchmark_adapters import execution, reference as adapter
from benchmark_adapters.protocol import verify_release
from evaluation.serving import _quantiles
from laland import hl_reference as base
from reference_audit import snapshot
from reference_audit.snapshot import check


DECODER = "7890438c05733167e2dd5beb8fc64ffd90a7c6a955dca3efba4309d24992ab00"


class First:
    """Observe appended IDs at the stopping check. Never request an early stop."""

    def __init__(self, x, limit, clock):
        self.batch, self.width = x.shape
        self.limit = limit
        self.clock = clock
        self.off = torch.zeros(self.batch, dtype=torch.bool, device=x.device)
        self.calls = 0
        self.first = None
        self.timestamp = None

    def __call__(self, input_ids, scores, **unused):
        self.calls += 1
        check(
            self.calls <= self.limit
            and input_ids.shape == (self.batch, self.width + self.calls)
            and input_ids.device == self.off.device
            and input_ids.dtype == torch.long,
            "expected exactly one new token per greedy step",
        )
        if self.calls == 1:
            self.first = input_ids[:, -1].tolist()
            self.timestamp = self.clock()
        return self.off

    def confirm(self, sequences):
        check(
            self.first is not None
            and self.timestamp is not None
            and self.calls == max(map(len, sequences))
            and self.first == [seq[0] for seq in sequences],
            "missing or incorrect first observation",
        )


@dataclass(frozen=True)
class Observation:
    batch: int
    prompt: int
    slots: int
    control: float
    observed: float
    first: float


class Invocation:
    """Present the original Reference decoder with a one-call view of its actual model."""

    def __init__(self, ref, measure):
        self.ref = ref
        self.measure = measure
        self.inputs = ref.inputs
        self.checked_scores = ref.checked_scores
        self.model = self
        self.devices = tuple(sorted({p.device for p in ref.model.parameters()}, key=str))
        self.begin = None
        self.end = None
        self.hook = None

    def clock(self):
        return execution.clock(self.devices)

    def generate(self, **kwargs):
        check(
            self.begin is None and "stopping_criteria" not in kwargs,
            "expected the original decoder and one generation",
        )
        x = kwargs["input_ids"]
        if self.measure:
            self.hook = First(x, kwargs["max_new_tokens"], self.clock)
            kwargs["stopping_criteria"] = [self.hook]
        self.begin = self.clock()
        return self.ref.model.generate(**kwargs)

    def call(self, prompts, limit, eos):
        # The same unmodified decoder, EOS truncation, cache and text-only processor.
        output = base.Reference.generate(self, prompts, limit, eos, documents=None, seed=0)
        self.end = self.clock()
        check(
            self.begin is not None
            and 0 < self.end - self.begin
            and isfinite(self.end - self.begin),
            "invalid time interval",
        )
        if self.measure:
            self.hook.confirm(output)
            check(self.begin < self.hook.timestamp <= self.end, "invalid first-token time")
        return output


class Paired:
    """Consume only batches prepared by the verified blind reference adapter."""

    def __init__(self, ref):
        check(type(ref) is base.Reference, "expected pinned reference decoder")
        check(sha256(Path(base.__file__).read_bytes()).hexdigest() == DECODER, "reference source")
        self.ref = ref
        self.text_vocab = ref.text_vocab
        self.model = ref.model
        self.device = ref.device
        self.records = []

    def generate(self, prompts, limit, eos, documents, seed):
        check(
            documents is None and seed == 0 and prompts and len({len(p) for p in prompts}) == 1,
            "nonuniform reference batch",
        )
        control = Invocation(self.ref, False)
        observed = Invocation(self.ref, True)
        clean = control.call(prompts, limit, eos)
        replay = observed.call(prompts, limit, eos)
        check(replay == clean, "instrumentation changed emitted IDs")
        self.records.append(
            Observation(
                len(prompts),
                len(prompts[0]),
                len(prompts) * observed.hook.calls,
                control.end - control.begin,
                observed.end - observed.begin,
                observed.hook.timestamp - observed.begin,
            )
        )
        return clean


def summarize(pred, records):
    """Preserve partial final batches separately. Keep timings per batch, never per item."""
    timings = pred["timings"]
    count = pred["pin"]["count"]
    check(
        records and sum(r.batch for r in records) == count and len(records) == len(timings),
        "missing generation",
    )
    for r, t in zip(records, timings, strict=True):
        check(
            t["ttft"] is None
            and (t["batch"], t["prompt"], t["scheduled_slots"]) == (r.batch, r.prompt, r.slots),
            "driver and decoder disagree",
        )
        check(
            0 < r.batch <= pred["batch"]
            and 0 < r.first <= r.observed
            and 0 < r.control
            and r.observed + r.control <= t["seconds"]
            and isfinite(t["seconds"]),
            "invalid time or batch",
        )
    groups = {}
    for size in sorted({r.batch for r in records}):
        part = [r for r in records if r.batch == size]
        groups[str(size)] = dict(
            batches=len(part),
            requests=len(part) * size,
            control_seconds=_quantiles([r.control for r in part]),
            instrumented_seconds=_quantiles([r.observed for r in part]),
            first_id_seconds=_quantiles([r.first for r in part]),
            instrumented_over_control=_quantiles([r.observed / r.control for r in part]),
        )
    elapsed = sum(t["seconds"] for t in timings)
    return dict(
        method="first-greedy-id-v2",
        timing_scope=pred["timing_scope"],
        decoder=DECODER,
        fixture=pred["fixture"],
        device=pred["device"],
        gpus=pred["gpus"],
        registry=pred["registry"],
        model=pred["model"],
        checkpoint=pred["checkpoint"],
        revision=pred["revision"],
        suite=pred["pin"]["id"],
        requests_sha256=pred["pin"]["export_sha256"],
        template_sha256=pred["pin"]["template_sha256"],
        tokenizer=pred["tokenizer"],
        batch_cap=pred["batch"],
        requests=count,
        groups=groups,
        scheduled_slots_per_pass=sum(r.slots for r in records),
        charged_passes=2,
        paired_batch_wall_seconds=elapsed,
        paired_batch_gpu_seconds=None if pred["fixture"] else elapsed * pred["gpus"],
        eligible_for_serving_gate=False,
    )


@torch.inference_mode()
def _profile(
    ref,
    *,
    snapshot_pin,
    variant,
    prepared,
    registry,
    trusted_sha256,
    encoder,
    stream,
    batch,
    fixture,
    tokenizer_bytes=None,
):
    spec = verify_release(variant, prepared, registry=registry, trusted_sha256=trusted_sha256)
    check(
        spec["mode"] == "generate" and spec["protocol"]["track"] == "base",
        "text generation on the base track only",
    )
    if not fixture:
        check(
            snapshot_pin
            == dict(
                model=snapshot.MODEL,
                revision=snapshot.REVISION,
                checkpoint=snapshot.load()["projected_snapshot_sha256"],
            )
            and encoder.tokenizer_sha256 == snapshot.REFERENCE
            and 0 < encoder.context <= snapshot.NATIVE
            and encoder.text_vocab == snapshot.ASSIGNED,
            "native reference only",
        )
    driver = Paired(ref)
    pred = adapter.predict_reference(
        driver,
        snapshot=snapshot_pin,
        variant=variant,
        prepared=prepared,
        registry=registry,
        trusted_sha256=trusted_sha256,
        encoder=encoder,
        stream=stream,
        batch=batch,
        fixture=fixture,
        tokenizer_bytes=tokenizer_bytes,
    )
    return summarize(pred, driver.records)


def fixture_profile(
    ref, *, snapshot, variant, prepared, registry, trusted_sha256, encoder, stream, batch
):
    """CPU doubles only. No scoring, network, model loading or hardware evidence."""
    return _profile(
        ref,
        snapshot_pin=snapshot,
        variant=variant,
        prepared=prepared,
        registry=registry,
        trusted_sha256=trusted_sha256,
        encoder=encoder,
        stream=stream,
        batch=batch,
        fixture=True,
    )


def native_profile(
    ref,
    *,
    intent,
    reference_dir,
    nex_tokenizer,
    registered,
    upstream,
    handoff,
    panel,
    locked,
    registry,
    checkpoints,
    variant_index,
    encoder,
    stream,
    batch,
):
    """One already authorized base-panel variant after the original independent preflight."""
    from reference_audit.native import preflight_native

    _, variants, _ = preflight_native(
        intent,
        reference_dir=reference_dir,
        nex_tokenizer=nex_tokenizer,
        registered=registered,
        upstream=upstream,
        handoff=handoff,
        panel=panel,
        locked=locked,
        checkpoints=checkpoints,
        registry=registry,
    )
    check(
        type(variant_index) is int and 0 <= variant_index < len(variants), "unknown panel variant"
    )
    return _profile(
        ref,
        snapshot_pin=intent["reference"]["snapshot"],
        variant=variants[variant_index],
        prepared=panel["exports"][variant_index][snapshot.REFERENCE],
        registry=registry,
        trusted_sha256=panel["registry"],
        encoder=encoder,
        stream=stream,
        batch=batch,
        fixture=False,
        tokenizer_bytes=(Path(reference_dir) / "tokenizer.json").read_bytes(),
    )
