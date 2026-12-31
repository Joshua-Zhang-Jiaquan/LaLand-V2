"""Full-width CPU synthetic prefill and additive-memory exclusion check for cycle four."""

import json
import math
from dataclasses import replace

import torch
from torch.nn import functional as F

from cycle_four.model import make
from data import check
from evaluation.development import CAPS
from iterative.local import archive_bytes

SEED = 83


def reference(prefix, excluded):
    """Recompute FP64 writes from archived K/V, skipping exact pages entirely."""
    result = torch.zeros_like(prefix.full, dtype=torch.float64)
    offset = 0
    for keys, values in zip(prefix.keys.chunks, prefix.values.chunks, strict=True):
        for k, v in zip(keys.split(256, 1), values.split(256, 1), strict=True):
            keep = [i for i in range(k.size(1)) if offset + i not in excluded]
            key = k[:, keep].double()
            phi = torch.cat((key.softmax(-1), (-key).softmax(-1)), -1)
            phi *= math.sqrt(key.size(-1) / 2)
            value = F.pad(v[:, keep].double(), (0, 1), value=1.0)
            result += (phi.transpose(-1, -2) @ value).sum(1, keepdim=True)
            offset += k.size(1)
    check(offset == prefix.keys.size(1), "incomplete archive")
    return result


def verify(prefix, bank, chosen):
    raw, count = bank[0], bank[4]
    pages = prefix.keys.size(1)
    exclude = {pages - 1, *chosen.flatten().tolist()}
    check(len(exclude) == 3 and min(exclude) >= 0 and max(exclude) == pages - 1, "exact pages")
    check(count.item() == (pages - len(exclude)) * 16 and raw.dtype == torch.float32, "mass count")
    expected = reference(prefix, exclude)
    check((expected[..., -1] > 0).all() and (raw[..., -1] > 0).all(), "zero or invalid mass")
    # Scale each numerator error by its own positive reference mass. This stays
    # well conditioned even when the true signed numerator cancels to zero.
    error = (raw.double() - expected).abs() / expected[..., -1:]
    check(error.amax() <= 1e-5, "exclusion replay mismatch")
    return dict(
        relative_mass_error=error[..., -1].amax().item(),
        scaled_numerator_error=error[..., :-1].amax().item(),
    )


@torch.inference_mode()
def probe(arm, widths=CAPS):
    """Branch a question from each prefix without writing earlier questions back."""
    check(
        arm in ("F2", "H2")
        and widths
        and tuple(sorted(set(widths))) == tuple(widths)
        and all(type(w) is int and 256 <= w <= CAPS[-1] and w % 32 == 0 for w in widths),
        "probe schedule",
    )
    torch.random.default_generator.manual_seed(SEED)
    model = make(arm, "tiny").eval()
    model.cfg = replace(model.cfg, max_seq=CAPS[-1])
    model.refiner.cfg = model.cfg
    tokens = torch.randint(64, (1, widths[-1]))
    key = torch.arange(80, 88)
    evidence = 128
    tokens[0, evidence : evidence + 8] = key
    tokens[0, evidence + 8 : evidence + 12] = torch.arange(90, 94)
    base, offset = None, 0
    summaries = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for width in widths:
            base = model.commit(tokens[:, offset : width - 64], state=base)
            offset = width - 64
            question = tokens[:, offset : offset + 32].clone()
            question[:, -8:] = key
            state = model.commit(question, state=base)
            dummy = torch.full((1, 1, 32), model.cfg.mask_id)
            rot = model.rotation(dummy, width - 32)
            bank, pages = model.prepare(dummy, rot, False, False, state, read_only=True)[1:3]
            check(pages[0, 0, 0].item() == evidence // 16, "reserved key was not selected")
            check(
                torch.equal(bank[5].ids[0, 0, :16], tokens[0, evidence : evidence + 16]), "address"
            )
            errors = verify(state, bank, pages)
            original = state.index.clone()
            scores, _, ids, mass, after = model.predict(state, return_state=True)
            first, _, single, _ = model.predict(
                state, generate=False, diagnostics={"no_feedback": True}
            )
            check(
                all(torch.isfinite(x).all() for x in (scores, first, mass))
                and torch.equal(ids, single)
                and torch.equal(ids, pages[:, 0]),
                "read changed retrieval or produced nonfinite predictions",
            )
            check(
                torch.equal(state.index, original)
                and state.keys.size(1) == width // 16 - 2
                and after.keys.size(1) == after.copy_ids.size(1) == width // 16,
                "unexpected archive mutation",
            )
            if width == model.cfg.max_seq:
                try:
                    model.predict(after, generate=False)
                except ValueError as exc:
                    check("no room" in str(exc), "unexpected overflow error")
                else:
                    raise AssertionError("prediction accepted beyond maximum context")
            summaries.append(
                dict(
                    width=width,
                    gap=width - 40 - (evidence + 12),
                    carry_bytes=archive_bytes(after)["total"],
                    **errors,
                )
            )
            del after, state, bank, original
    return summaries


def run():
    with torch.random.fork_rng(devices=[]):
        return dict(
            device="cpu",
            precision="bf16_autocast",
            torch=torch.__version__,
            seed=SEED,
            architecture="tiny",
            results=[dict(arm=name, probes=probe(name)) for name in ("F2", "H2")],
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(), indent=2, allow_nan=False))
